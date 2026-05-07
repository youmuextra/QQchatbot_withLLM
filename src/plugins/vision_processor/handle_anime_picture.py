import io
import asyncio
import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as ort
from nonebot.log import logger
from huggingface_hub import hf_hub_download
from concurrent.futures import ThreadPoolExecutor


class WDTaggerV3:
    def __init__(self, model_repo="SmilingWolf/wd-swinv2-tagger-v3", threshold=0.35):
        self.threshold = threshold
        self.model_size = 448

        # 加载模型和标签
        print(f"正在从 {model_repo} 加载资源...")
        model_path = hf_hub_download(repo_id=model_repo, filename="model.onnx")
        tags_path = hf_hub_download(repo_id=model_repo, filename="selected_tags.csv")

        # 初始化 ONNX 会话
        # 自动选择 GPU (CUDA) 或 CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        # 解析标签
        self.tags_df = pd.read_csv(tags_path)
        self.tag_names = self.tags_df["name"].tolist()

        # 准备线程池用于处理 CPU 密集型任务
        self.executor = ThreadPoolExecutor(max_workers=2)

    def _preprocess(self, img: Image.Image):
        """同步方法：图像预处理 (核心计算)"""
        # 填充为白色背景的正方形
        img = img.convert("RGBA")
        canvas = Image.new("RGBA", img.size, (255, 255, 255, 255))
        canvas.alpha_composite(img)
        img = canvas.convert("RGB")

        # 等比例缩放并填充
        max_dim = max(img.size)
        pad_img = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        pad_img.paste(img, ((max_dim - img.size[0]) // 2, (max_dim - img.size[1]) // 2))
        img = pad_img.resize((self.model_size, self.model_size), Image.BICUBIC)

        # 转换为 BGR 格式的 Numpy 数组 (WD 系列模型要求)
        image_data = np.array(img).astype(np.float32)
        image_data = image_data[:, :, ::-1]  # RGB -> BGR
        image_data = np.expand_dims(image_data, axis=0)
        return image_data

    def _sync_inference(self, image_bytes: bytes):
        """同步方法：完整的推理链路"""
        try:
            # 字节流转图片
            img = Image.open(io.BytesIO(image_bytes))
            input_data = self._preprocess(img)

            # 推理
            probs = self.session.run(None, {self.input_name: input_data})[0][0]

            # 结果解析
            res = []
            for i, p in enumerate(probs):
                # 排除 Rating 标签 (通常在 csv 的前几个或者有专门 category)
                # 如果你只需要 General 标签，可以根据 category 列过滤
                if p >= self.threshold:
                    res.append((self.tag_names[i], float(p)))

            res.sort(key=lambda x: x[1], reverse=True)
            return {"status": "success", "tags": dict(res)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    async def predict(self, image_bytes: bytes):
        """异步入口：在线程池中执行推理，不阻塞主循环"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self._sync_inference, image_bytes)

async def get_tagger_tags(img_bytes) -> list:
    tagger = WDTaggerV3(threshold=0.35)
    result = await tagger.predict(img_bytes)
    tags = []
    if result["status"] == "success":
        tags = list(result["tags"])[:20]
    else:
        logger.error(f"TAGGER 出错 : {result.get('message', 'UNKNOWN ERROR')}")
    return tags