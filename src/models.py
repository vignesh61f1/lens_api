import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel as SiglipModel, AutoModelForCausalLM
from src.config import DEVICE, DTYPE, SIGLIP_MODEL_ID, NARRATIVE_MODEL_ID


class AIModels:
    def __init__(self):
        print(f"Initializing AI Models on {DEVICE.upper()} with precision {DTYPE}...")

        # 1. Semantic Layer (SigLIP)
        print(f"Loading Semantic Engine: {SIGLIP_MODEL_ID}")
        self.siglip_processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        self.siglip_model = (
            SiglipModel.from_pretrained(SIGLIP_MODEL_ID, torch_dtype=DTYPE)
            .to(DEVICE)
            .eval()
        )

        # 2. Narrative Layer (Florence-2)
        print(f"Loading Narrative Engine: {NARRATIVE_MODEL_ID}")
        self.narrative_processor = AutoProcessor.from_pretrained(
            NARRATIVE_MODEL_ID, trust_remote_code=True
        )
        self.narrative_model = (
            AutoModelForCausalLM.from_pretrained(
                NARRATIVE_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE
            )
            .to(DEVICE)
            .eval()
        )

        print(f"Models ready on {DEVICE.upper()}.")

    @torch.no_grad()
    def get_image_embedding(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.siglip_processor(images=image, return_tensors="pt").to(
            DEVICE, dtype=DTYPE
        )
        outputs = self.siglip_model.get_image_features(**inputs)
        vector = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        vector = vector.float()
        vector = vector / vector.norm(p=2, dim=-1, keepdim=True)
        return vector.cpu().numpy().flatten().tolist()

    @torch.no_grad()
    def get_image_embeddings_batch(self, image_paths: list) -> list:
        images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            if max(img.size) > 512:
                img.thumbnail((512, 512), Image.LANCZOS)
            images.append(img)
            
        inputs = self.siglip_processor(images=images, return_tensors="pt").to(DEVICE, dtype=DTYPE)
        outputs = self.siglip_model.get_image_features(**inputs)
        vectors = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        vectors = vectors.float()
        vectors = vectors / vectors.norm(p=2, dim=-1, keepdim=True)
        return vectors.cpu().numpy().tolist()

    @torch.no_grad()
    def get_text_embedding(self, text):
        inputs = self.siglip_processor(
            text=[text], padding="max_length", return_tensors="pt"
        ).to(DEVICE)
        outputs = self.siglip_model.get_text_features(**inputs)
        vector = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        vector = vector.float()
        vector = vector / vector.norm(p=2, dim=-1, keepdim=True)
        return vector.cpu().numpy().flatten().tolist()

    @torch.no_grad()
    def generate_captions_batch(self, image_paths: list) -> list:
        """Generate captions for multiple images in one Florence-2 forward pass."""
        try:
            images = []
            for p in image_paths:
                img = Image.open(p)
                img.thumbnail((768, 768))
                images.append(img.convert("RGB"))

            task_prompt = "<MORE_DETAILED_CAPTION>"
            prompts = [task_prompt] * len(images)

            inputs = self.narrative_processor(
                text=prompts, images=images, return_tensors="pt", padding=True
            ).to(DEVICE, dtype=DTYPE)

            generated_ids = self.narrative_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=100,
                num_beams=1,
                do_sample=False,
                early_stopping=False,
            )

            raw_captions = self.narrative_processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )

            captions = []
            for i, (raw, img) in enumerate(zip(raw_captions, images)):
                parsed = self.narrative_processor.post_process_generation(
                    raw, task=task_prompt, image_size=(img.width, img.height)
                )
                caption = parsed.get(task_prompt, "A photo.")
                caption = caption.replace("<pad>", "").strip()
                captions.append(caption)
            return captions

        except Exception as e:
            print(f"Florence-2 batch failed: {e}, falling back to per-image")
            return [self.generate_caption(p) for p in image_paths]

    @torch.no_grad()
    def generate_caption(self, image_path):
        try:
            image = Image.open(image_path)
            image.thumbnail((768, 768))
            image = image.convert("RGB")

            task_prompt = "<MORE_DETAILED_CAPTION>"

            inputs = self.narrative_processor(
                text=task_prompt, images=image, return_tensors="pt"
            ).to(DEVICE, dtype=DTYPE)

            generated_ids = self.narrative_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=100,
                num_beams=1,
                do_sample=False,
                early_stopping=False,
            )

            caption = self.narrative_processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]

            caption = self.narrative_processor.post_process_generation(
                caption, task=task_prompt, image_size=(image.width, image.height)
            )

            return caption.get(task_prompt, "A photo.").replace("<pad>", "").strip()

        except Exception as e:
            print(f"[WARN] Florence-2 failed on {image_path}: {e}")
            return "A custom photo."
