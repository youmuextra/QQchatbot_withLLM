import nonebot
from nonebot.adapters.onebot.v11 import Adapter as ONEBOT_V11_Adapter

# 初始化 NoneBot
nonebot.init()

# 注册 QQ 适配器
driver = nonebot.get_driver()
driver.register_adapter(ONEBOT_V11_Adapter)

# 加载插件目录（加载你写代码的地方）
nonebot.load_plugins("src/plugins")

if __name__ == "__main__":
    nonebot.run()