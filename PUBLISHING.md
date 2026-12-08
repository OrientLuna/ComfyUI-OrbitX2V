# Publishing Guide for `ComfyUI-OrbitX2V` (GitHub + Comfy Registry + ComfyUI-Manager)

## 1. Push Code & Tag Release on GitHub (`v0.4.3`+)
```bash
cd ComfyUI-OrbitX2V
git status
git add .
git commit -m "feat(v0.4.3): add GPU-assisted LoRA patching, ModelPatcherDynamic clone fixes, and orbit-x2v>=0.4.3"
git branch -M main
git push -u origin main
git tag -a v0.4.3 -m "ComfyUI-OrbitX2V v0.4.3"
git push origin v0.4.3
```

> Note: Make sure `orbit-x2v>=0.4.3` is published on PyPI first (or temporarily replace `orbit-x2v>=0.4.3` in `requirements.txt` with `git+https://github.com/OrientLuna/OrbitX2V.git` before PyPI upload completes).

---

## 2. Publish to Comfy Registry (`registry.comfy.org`)

`pyproject.toml` and `.github/workflows/publish.yml` are already configured with:
- `PublisherId = "orientluna"`
- `DisplayName = "OrbitX2V"`
- `includes = ["example_workflows"]`

Steps to activate automatic publishing:
1. Go to [https://registry.comfy.org](https://registry.comfy.org) and sign in with GitHub.
2. Create publisher **`orientluna`** (must match `PublisherId` in `pyproject.toml`) and generate a **Registry API Key** under Publisher Settings.
3. Open `github.com/OrientLuna/ComfyUI-OrbitX2V/settings/secrets/actions` and create repository secret:
   - Name: `REGISTRY_ACCESS_TOKEN`
   - Value: `<your registry api key>`
4. Either push a version bump commit modifying `pyproject.toml` on `main`, or trigger `.github/workflows/publish.yml` manually via **Actions -> Publish to Comfy Registry -> Run workflow**!

Users can then install cleanly via:
```bash
comfy node install comfyui-orbitx2v
```

---

## 3. Submit PR to `ltdrdata/ComfyUI-Manager`

Many one-click Windows/Linux distributions resolve missing nodes from `custom-node-list.json` in `ltdrdata/ComfyUI-Manager`.

Fork `https://github.com/ltdrdata/ComfyUI-Manager`, append this JSON block inside `custom-node-list.json` -> `custom_nodes` array (keeping formatting clean), and open a PR:

```json
    {
      "author": "OrientLuna",
      "title": "OrbitX2V",
      "reference": "https://github.com/OrientLuna/ComfyUI-OrbitX2V",
      "files": [
        "https://github.com/OrientLuna/ComfyUI-OrbitX2V"
      ],
      "install_type": "git-clone",
      "description": "Native ComfyUI nodes for OrbitX2V: run co-designed MiniMini-H3 (FL2VA/Ref2VA/Regen2K), LingBot-Video-MoE, and UMA workloads cleanly, plus MAGI-2 deployment planning."
    }
```
