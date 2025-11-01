from enum import Enum

class VisualizationType(Enum):
    pk_total_exp = "pk_total_exp"
    dark_talent = "dark_talent"
    fire_talent = "fire_talent"
    water_talent = "water_talent"
    wind_talent = "wind_talent"
    light_talent = "light_talent"
    
    @classmethod
    def get(cls, name: str):
        for e in cls:
            if e.value == name:
                return e
        raise ValueError(f"Unknown VisualizationType name: {name}"
                         )
    
class ShowType(Enum):
    scatter = "scatter"
    trend = "trend"
    residual_hist = "residual_hist"
    loglog_residual = "loglog_residual"
    
    @classmethod
    def get(cls, name: str):
        for e in cls:
            if e.value == name:
                return e
        raise ValueError(f"Unknown ShowType name: {name}"
                         )
    
class TalentType(Enum):
    fire = "fire_talent"
    water = "water_talent"
    wind = "wind_talent"
    light = "light_talent"
    dark = "dark_talent"


# 默认配置（供命令行入口使用）
# 默认数据库文件路径（可通过 --db-path 覆盖）
DEFAULT_DB_PATH = "./20251101.db"

# 默认可视化目标（使用 Enum.name）
# 可通过 --target 传入 Enum 的 name（如 pk_total_exp）或 value（中文描述）
DEFAULT_VISUALIZATION_TARGET = VisualizationType.pk_total_exp.value

# 默认显示类型（使用 Enum.name）
DEFAULT_SHOW_TYPE = ShowType.scatter.value