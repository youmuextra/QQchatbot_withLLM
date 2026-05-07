import re
import json
import httpx
import base64
from nonebot.log import logger

from src.plugins.vision_processor.handle_anime_picture import get_tagger_tags

# qwen2.5-vl 必须使用 chat 接口才能获得最佳多模态表现
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
VISION_MODEL = "qwen3-vl:4b"
# VISION_MODEL = "qwen3-vl:8b"

async def get_image_description(img_url: str, user_prompt: str = "") -> str:
    # 下载图片 (增加 verify=False 防止某些环境下的 SSL 错误)
    async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
        img_resp = await client.get(img_url)
        if img_resp.status_code != 200:
            return f"图片下载失败 (状态码 {img_resp.status_code})"
        img_base64 = base64.b64encode(img_resp.content).decode('utf-8')

    analysis = await qwen_get_info(img_base64)
    description = analysis["description"]
    is_anime = analysis["is_anime"]

    if is_anime:
        logger.info("检测到动漫图片，准备调用 TAGGER")
        tags = await get_tagger_tags(img_resp.content)
        if tags:
            tag_display = " ".join(tags)
            final_description = f"\n图片标签：{tag_display}"
            # TODO
        else:
            final_description = f"视觉分析结果：{description}"
    else:
        final_description = f"视觉分析结果：{description}"

    return final_description

async def qwen_get_info(img_base64: str, user_prompt: str = ""):
    logger.info(f"[视觉系统] 启动模型: {VISION_MODEL}")

    try:
        # 构造符合 Qwen2.5-VL 要求的 Chat 格式
        qwen_prompt = (
            "请详细描述这张图片的内容，并判断是否是二次元/动漫图片，将结果以JSON格式返回，不要输出任何其他文字\n"
            "{\n"
            '   "is_anime": true/false,\n'
            '   "description": "对图片的详细描述"\n'
            "}"
        )

        payload = {
            "model": VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": qwen_prompt,
                    "images": [img_base64]
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,  # 视觉识别建议低随机性
                "num_predict": 2048  # 限制输出长度，加快回复
            }
        }

        # 3. 发送请求给 Ollama
        async with httpx.AsyncClient(timeout=150.0) as client:
            logger.info("正在思考图片内容...")
            response = await client.post(OLLAMA_CHAT_URL, json=payload)

            if response.status_code == 200:
                res_data = response.json()
                # 注意提取路径：message -> content
                raw_content = res_data.get("message", {}).get("content", "").strip()
                try:
                    json_str = re.search(r'\{.*\}', raw_content, re.DOTALL).group()
                    result = json.loads(json_str)
                    json_result = {
                        "is_anime": result.get("is_anime", False),
                        "description": result.get("description", "ERROR")
                    }
                except Exception:
                    logger.error(f"JSON 格式解析失败，原内容：{raw_content}")
                    json_result = {
                        "is_anime": False,
                        "description": "没看清发的什么东西"
                    }

                return json_result
            else:
                logger.error(f"Ollama 报错: {response.status_code} - {response.text}")
                return {
                    "is_anime": False,
                    "description": "没看清发的什么东西"
                }

    except Exception as e:
        logger.error(f"视觉模块底层崩溃：{e}")
        return {
            "is_anime": False,
            "description": "没看清发的什么东西"
        }