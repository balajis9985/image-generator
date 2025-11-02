# ===============================================================
# ⿡ IMPORTS AND DEPENDENCIES
# ===============================================================

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from io import BytesIO
from pathlib import Path
from pydantic import BaseModel, Field
import base64
import time
import torch
import logging
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler


# ===============================================================
# ⿢ APPLICATION CONFIGURATION
# ===============================================================

MODEL_ID = "stabilityai/stable-diffusion-2-1-base"
DEVICE = "cpu"

DEFAULT_STEPS = 35
DEFAULT_GUIDANCE = 8.5
DEFAULT_RESOLUTION = 512
MAX_STEPS = 50

APP_TITLE = "AI Image Generator (Enhanced v4.0)"
APP_DESCRIPTION = (
    "This API generates photorealistic images using Stable Diffusion with "
    "enhanced prompt enrichment, negative prompt filtering, and adaptive quality modes."
)
APP_VERSION = "4.0.0"


# ===============================================================
# ⿣ FASTAPI APP SETUP
# ===============================================================

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    contact={
        "name": "AI Backend Team",
        "email": "support@example.com",
        "url": "https://example-ai-backend.com"
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT"
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

images_dir = Path("generated_images")
images_dir.mkdir(exist_ok=True)
app.mount("/images", StaticFiles(directory=images_dir), name="images")


# ===============================================================
# ⿤ LOGGING
# ===============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# ===============================================================
# ⿥ MODEL INITIALIZATION
# ===============================================================

logger.info(f"🧠 Loading Stable Diffusion model: {MODEL_ID} on {DEVICE.upper()}...")

try:
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    pipe = pipe.to(DEVICE)
    logger.info("✅ Model loaded successfully and ready.")
except Exception as e:
    logger.error(f"❌ Model loading failed: {e}")
    raise RuntimeError(f"Failed to initialize Stable Diffusion pipeline: {e}")


# ===============================================================
# ⿦ PROMPT ENHANCEMENT UTILITIES
# ===============================================================

def enhance_prompt(prompt: str) -> str:
    """
    Dynamically enhances a user prompt for better detail, accuracy, and composition.
    """
    prompt = prompt.strip()

    # Context-sensitive styles
    context_styles = {
        "portrait": "portrait of a person, shallow depth of field, natural skin texture, realistic lighting",
        "landscape": "wide-angle, volumetric light, atmospheric perspective, natural tones, ultra-detailed terrain",
        "product": "studio lighting, clean white background, professional product shot, high dynamic range",
        "fantasy": "magical realism, ethereal atmosphere, vivid lighting, intricate environment, fantasy art",
        "architecture": "modern architectural design, realistic materials, accurate perspective, photorealistic render",
        "animal": "wildlife photo, natural lighting, detailed fur texture, expressive eyes"
    }

    style = ""
    for key, value in context_styles.items():
        if key in prompt.lower():
            style = value
            break

    # Global descriptors for realism
    global_descriptors = (
        ", ultra-detailed, 8k, photorealistic, cinematic lighting, "
        "global illumination, HDR, depth of field, artstation quality, "
        "realistic reflections, volumetric light, high contrast"
    )

    enhanced = f"{prompt}, {style}{global_descriptors}".strip(", ")
    logger.debug(f"Enhanced prompt: {enhanced}")
    return enhanced


# ===============================================================
# ⿧ IMAGE GENERATION LOGIC
# ===============================================================

def generate_image(
    prompt: str,
    negative_prompt: str,
    height: int,
    width: int,
    steps: int,
    guidance_scale: float,
    quality_mode: str,
    seed: int | None = None
):
    try:
        # Adjust generation parameters based on quality mode
        if quality_mode == "fast":
            steps = min(20, steps)
            guidance_scale = min(6.0, guidance_scale)
        elif quality_mode == "high":
            steps = min(45, steps)
            guidance_scale = min(9.5, guidance_scale)

        steps = min(steps, MAX_STEPS)
        generator = torch.Generator(device=DEVICE).manual_seed(seed) if seed else None

        # Enhance the prompt
        final_prompt = enhance_prompt(prompt)

        logger.info(
            f"🖼 Generating image | Mode: {quality_mode} | Steps: {steps} | "
            f"Guidance: {guidance_scale} | Resolution: {width}x{height}"
        )

        output = pipe(
            prompt=final_prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator
        )

        return output.images[0]

    except Exception as e:
        logger.error(f"Image generation error: {e}")
        raise RuntimeError(f"Image generation failed: {e}")


# ===============================================================
# ⿨ REQUEST MODEL
# ===============================================================

class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Text description for image generation.")
    negative_prompt: str = Field(
        "blurry, deformed, low quality, bad anatomy, distorted face, watermark, text, extra limbs",
        description="Negative prompt to remove undesired artifacts."
    )
    height: int = Field(DEFAULT_RESOLUTION, ge=128, le=768)
    width: int = Field(DEFAULT_RESOLUTION, ge=128, le=768)
    guidance_scale: float = Field(DEFAULT_GUIDANCE, ge=1.0, le=15.0)
    num_inference_steps: int = Field(DEFAULT_STEPS, ge=5, le=MAX_STEPS)
    seed: int | None = Field(None, description="Optional random seed for reproducibility.")
    quality_mode: str = Field(
        "balanced", pattern="^(fast|balanced|high)$",
        description="Choose between fast, balanced, or high-quality generation."
    )


# ===============================================================
# ⿩ ROUTES
# ===============================================================

@app.post("/generate", summary="Generate an AI image from text prompt")
async def generate(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    logger.info(f"🎨 Received prompt: '{req.prompt}'")

    try:
        img = generate_image(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            height=req.height,
            width=req.width,
            steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            quality_mode=req.quality_mode,
            seed=req.seed
        )

        timestamp = int(time.time())
        img_filename = f"{timestamp}.png"
        img_path = images_dir / img_filename
        img.save(img_path)

        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        logger.info(f"✅ Image generated successfully at {img_path}")

        return JSONResponse({
            "status": "success",
            "prompt_used": req.prompt,
            "enhanced_prompt": enhance_prompt(req.prompt),
            "negative_prompt_used": req.negative_prompt,
            "quality_mode": req.quality_mode,
            "image_url": f"/images/{img_filename}",
            "image_base64": img_b64
        })

    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gallery", summary="List previously generated images")
def get_gallery():
    images = sorted(images_dir.glob("*.png"), reverse=True)
    urls = [f"/images/{img.name}" for img in images]
    logger.info(f"📂 Retrieved {len(urls)} images from gallery.")
    return {"total": len(urls), "images": urls}


# ===============================================================
# 🔟 ENTRY POINT
# ===============================================================

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting FastAPI server at http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
