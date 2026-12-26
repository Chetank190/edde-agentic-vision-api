"""The Docker image's files: what the Dockerfile copies must be in the build context .dockerignore allows."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_every_folder_the_dockerfile_copies_is_in_the_build_context():
    # .dockerignore is an allowlist; model3d/ was copied (2D -> 3D in the server) but not allowed
    docker = open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8").read()
    allowed = {line.strip()[1:].rstrip("/") for line in open(os.path.join(ROOT, ".dockerignore"), encoding="utf-8")
               if line.strip().startswith("!")}
    copied = re.findall(r"^COPY\s+(\S+?)/?\s+\S+$", docker, re.M)
    missing = [c for c in copied if c.rstrip("/") not in allowed and c != "*.py"]
    assert not missing, missing


def test_the_image_installs_what_model3d_imports():
    reqs = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read().lower()
    for pkg in ("shapely", "trimesh", "mapbox_earcut", "manifold3d"):
        assert re.search(rf"^{pkg}==", reqs, re.M), pkg
