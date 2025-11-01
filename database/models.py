from sqlalchemy.orm import registry
from sqlmodel import Field, SQLModel


class CheckModel(SQLModel, registry=registry()):
    pass



class ClanMembers(CheckModel, table=True):
    __tablename__ = "clan_members"
    viewer_id:int = Field(primary_key=True)
    user_name :str = Field(default=None)
    team_level :int = Field(default=None)
    total_power :int = Field(default=None)
    clan_name :str = Field(default=None)
    clan_id :int = Field(default=None)
    grade_rank: int = Field(default=None)
    arena_rank: int = Field(default=None)
    arena_group: int = Field(default=None)
    grand_arena_rank: int = Field(default=None)
    grand_arena_group: int = Field(default=None)
    unit_num :int = Field(default=None)
    princess_knight_rank_total_exp :int = Field(default=None)
    fire_talent: int = Field(default=None)
    water_talent: int = Field(default=None)
    wind_talent: int = Field(default=None)
    light_talent: int = Field(default=None)
    dark_talent: int = Field(default=None)
    last_login_time :int = Field(default=None)
    last_update :int = Field(default=None)