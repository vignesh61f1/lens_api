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

    @staticmethod
    def load_images(image_paths: list, max_size: int = 768) -> list:
        images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.LANCZOS)
            images.append(img)
        return images

    @torch.no_grad()
    def get_image_embeddings_batch(self, image_paths: list = None, images: list = None) -> list:
        if images is None:
            images = self.load_images(image_paths, max_size=512)
        else:
            images = [img.copy() for img in images]
            for img in images:
                if max(img.size) > 512:
                    img.thumbnail((512, 512), Image.LANCZOS)

        inputs = self.siglip_processor(images=images, return_tensors="pt").to(
            DEVICE, dtype=DTYPE
        )
        outputs = self.siglip_model.get_image_features(**inputs)
        vectors = (
            outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        )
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
    def _run_florence_task(
        self, task_prompt: str, images: list, max_new_tokens: int = 100
    ) -> list:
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

        results = []
        for raw, img in zip(raw_captions, images):
            parsed = self.narrative_processor.post_process_generation(
                raw, task=task_prompt, image_size=(img.width, img.height)
            )
            res = parsed.get(task_prompt, "A photo.").replace("<pad>", "").strip()
            results.append(res)
        return results

    @torch.no_grad()
    def generate_captions_batch(self, image_paths: list = None, images: list = None) -> list:
        try:
            if images is None:
                images = self.load_images(image_paths, max_size=768)

            captions = self._run_florence_task("<MORE_DETAILED_CAPTION>", images, 77)
            return captions

        except Exception as e:
            print(f"Florence-2 caption batch failed: {e}")
            count = len(images) if images else len(image_paths)
            return ["A photo." for _ in range(count)]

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
