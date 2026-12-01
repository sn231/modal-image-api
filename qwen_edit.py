import modal

app = modal.App("qwen-edit")
vol = modal.Volume.from_name("qwen-edit-models", create_if_missing=True)
MODEL_DIR = "/models"
BASE = f"{MODEL_DIR}/base"
LORA_DIR = f"{MODEL_DIR}/lora"
LORA_FILE = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "git+https://github.com/huggingface/diffusers",
        "transformers==4.57.1",
        "accelerate",
        "safetensors",
        "peft",
        "huggingface_hub[hf_transfer]",
        "Pillow",
        "requests",
        "fastapi[standard]",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=image, volumes={MODEL_DIR: vol}, timeout=3600, cpu=4, memory=8192)
def download():
    import os
    from huggingface_hub import snapshot_download, hf_hub_download

    snapshot_download("Qwen/Qwen-Image-Edit-2511", local_dir=BASE)
    if not os.path.exists(f"{LORA_DIR}/{LORA_FILE}"):
        hf_hub_download("lightx2v/Qwen-Image-Edit-2511-Lightning", LORA_FILE, local_dir=LORA_DIR)
    vol.commit()
    print("download done")


@app.cls(
    image=image,
    gpu="A100-80GB",
    volumes={MODEL_DIR: vol},
    secrets=[modal.Secret.from_name("qwen-edit-key")],
    scaledown_window=90,
    timeout=900,
    memory=32768,
    max_containers=1,
)
class Editor:
    @modal.enter()
    def load(self):
        import math, torch
        from diffusers import QwenImageEditPlusPipeline, FlowMatchEulerDiscreteScheduler

        cfg = {
            "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False,
            "max_image_seq_len": 8192, "max_shift": math.log(3), "num_train_timesteps": 1000,
            "shift": 1.0, "shift_terminal": None, "stochastic_sampling": False,
            "time_shift_type": "exponential", "use_beta_sigmas": False,
            "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
        }
        sched = FlowMatchEulerDiscreteScheduler.from_config(cfg)
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            BASE, scheduler=sched, torch_dtype=torch.bfloat16
        ).to("cuda")
        self.pipe.load_lora_weights(LORA_DIR, weight_name=LORA_FILE)
        self.pipe.fuse_lora()
        self.pipe.set_progress_bar_config(disable=True)

    @modal.fastapi_endpoint(method="POST")
    def edit(self, req: dict):
        import base64, io, os, time, requests, torch
        from fastapi import HTTPException
        from PIL import Image

        if req.get("key") != os.environ["EDIT_KEY"]:
            raise HTTPException(status_code=403, detail="bad key")
        imgs = []
        for s in req.get("images", [])[:3]:
            if s.startswith("http"):
                data = requests.get(s, timeout=60).content
            else:
                data = base64.b64decode(s.split(",")[-1])
            imgs.append(Image.open(io.BytesIO(data)).convert("RGB"))
        if not imgs:
            raise HTTPException(status_code=400, detail="need images")
        seed = int(req.get("seed", 0)) or int(time.time())
        t = time.time()
        out = self.pipe(
            image=imgs if len(imgs) > 1 else imgs[0],
            prompt=req["prompt"],
            negative_prompt=req.get("negative_prompt", " "),
            num_inference_steps=int(req.get("steps", 4)),
            true_cfg_scale=float(req.get("cfg", 1.0)),
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return {"seed": seed, "seconds": round(time.time() - t, 1),
                "image": base64.b64encode(buf.getvalue()).decode()}
