
import os
import socket

os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")


_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_only_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_only_getaddrinfo

from huggingface_hub import snapshot_download

REPO = "timm/vit_small_patch16_dinov3.lvd1689m"


def main():
    path = snapshot_download(REPO)
    print(f"cached at: {path}")
    for f in sorted(os.listdir(path)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
