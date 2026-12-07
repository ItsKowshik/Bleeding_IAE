"""Target assignment (center-sampling, FCOS/TriDet-style -- not specified
in the reference paper, see docs/plan.md sec 6a) and the combined loss,
paper Eq. 5:

    L = (1/N_pos) * sum(sigma_IoU * L_cls + L_reg) + (1/N_neg) * sum(L_cls)

L_cls = focal loss, L_reg = temporal DIoU loss, sigma_IoU = tIoU between a
positive location's predicted interval and its matched ground-truth event
(detached -- used as a soft target weight, not backpropagated through).

Classes (bleeding, mechanical) are independent binary problems throughout,
per docs/plan.md's head design -- this module loops over classes and sums.
"""
import torch
import torch.nn.functional as F


def assign_targets(outputs, events_per_class, level_ranges, class_names, device):
    """For each level and each class, return:
      pos_mask:    (T_l,) bool
      target_left, target_right: (T_l,) float, valid where pos_mask is True
    as a dict[class_name] -> list of per-level dicts, aligned with `outputs`.
    """
    targets = {c: [] for c in class_names}
    for level_out in outputs:
        t_l = level_out["cls_logits"].shape[-1]
        center_time = level_out["center_time"]  # (T_l,)
        lo, hi = level_ranges[level_out["level"]]
        for c in class_names:
            pos_mask = torch.zeros(t_l, dtype=torch.bool, device=device)
            target_left = torch.zeros(t_l, device=device)
            target_right = torch.zeros(t_l, device=device)
            for (start, end) in events_per_class.get(c, []):
                duration = end - start
                if not (lo <= duration < hi):
                    continue
                in_event = (center_time >= start) & (center_time < end)
                pos_mask = pos_mask | in_event
                target_left = torch.where(in_event, center_time - start, target_left)
                target_right = torch.where(in_event, end - center_time, target_right)
            targets[c].append({"pos_mask": pos_mask, "target_left": target_left, "target_right": target_right})
    return targets


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Standard binary focal loss (Lin et al. RetinaNet defaults -- the
    paper cites focal loss but doesn't restate its own alpha/gamma)."""
    
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * ce * (1 - p_t).pow(gamma)


def diou_loss_1d(pred_start, pred_end, gt_start, gt_end):
    
    
    inter = (torch.minimum(pred_end, gt_end) - torch.maximum(pred_start, gt_start))
    union = (pred_end - pred_start) + (gt_end - gt_start) - inter
    iou = inter / union
    enclose_start = torch.minimum(pred_start, gt_start)
    enclose_end = torch.maximum(pred_end, gt_end)
    enclose_len = (enclose_end - enclose_start)
    center_pred = (pred_start + pred_end) / 2
    center_gt = (gt_start + gt_end) / 2
    center_dist_sq = (center_pred - center_gt) ** 2
    diou = iou - center_dist_sq / (enclose_len ** 2)
    return 1 - diou, iou.detach()


def compute_loss(outputs, events_per_class, level_ranges, class_names, device):
    """Returns (total_loss, per-class diagnostics dict) for one video."""
    targets = assign_targets(outputs, events_per_class, level_ranges, class_names, device)

    total_loss = torch.zeros((), device=device)
    diagnostics = {}

    for ci, c in enumerate(class_names):
        pos_focal_terms, reg_terms, neg_focal_terms = [], [], []
        n_pos_total = 0

        for level_out, tgt in zip(outputs, targets[c]):
            logits = level_out["cls_logits"][0, ci]  # (T_l,)
            pos_mask = tgt["pos_mask"]
            neg_mask = ~pos_mask
            n_pos = int(pos_mask.sum().item())
            n_pos_total += n_pos

            if n_pos > 0:
                center = level_out["center_time"][pos_mask]
                pred_left = level_out["reg"][0, 0][pos_mask]
                pred_right = level_out["reg"][0, 1][pos_mask]
                pred_start, pred_end = center - pred_left, center + pred_right
                gt_start = center - tgt["target_left"][pos_mask]
                gt_end = center + tgt["target_right"][pos_mask]

                diou, sigma_iou = diou_loss_1d(pred_start, pred_end, gt_start, gt_end)
                reg_terms.append(diou)

                pos_focal = focal_loss(logits[pos_mask], torch.ones(n_pos, device=device))
                pos_focal_terms.append(sigma_iou * pos_focal)

            if neg_mask.any():
                neg_focal = focal_loss(logits[neg_mask], torch.zeros(int(neg_mask.sum().item()), device=device))
                neg_focal_terms.append(neg_focal)

        n_pos_total = max(n_pos_total, 1)  # avoid div-by-zero when a class has no positives in this video
        n_neg_total = sum(t.numel() for t in neg_focal_terms) or 1

        pos_term = (torch.cat(pos_focal_terms).sum() + torch.cat(reg_terms).sum()) / n_pos_total if pos_focal_terms else torch.zeros((), device=device)
        neg_term = torch.cat(neg_focal_terms).sum() / n_neg_total if neg_focal_terms else torch.zeros((), device=device)

        class_loss = pos_term + neg_term
        total_loss = total_loss + class_loss
        diagnostics[c] = {"n_pos": n_pos_total if n_pos_total > 1 or pos_focal_terms else 0, "loss": class_loss.item()}

    return total_loss, diagnostics
