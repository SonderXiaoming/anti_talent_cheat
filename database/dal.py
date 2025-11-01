from typing import List
from sqlalchemy import select

from .models import ClanMembers
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


class SQLA:
    def __init__(self, path: str):
        self.engine = create_async_engine(
            f"sqlite+aiosqlite:///{path}", pool_recycle=1500
        )
        self.async_maker = async_sessionmaker(
            self.engine, expire_on_commit=False, class_=AsyncSession
        )
        

    async def get_all_user(self, page:int=0, one_page:int = 100) -> List[ClanMembers]:
        async with self.async_maker() as session:
            if page != 0:
                return (await session.execute(select(ClanMembers).offset(page*one_page).limit(one_page))).scalars().all()
            else:
                return (await session.execute(select(ClanMembers))).scalars().all() # Get all records
            
    async def get_user_by_fire_talent(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.fire_talent >= max))).scalars().all()
        
    async def get_user_by_wind_talent(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.wind_talent >= max))).scalars().all()
        
    async def get_user_by_water_talent(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.water_talent >= max))).scalars().all()
        
    async def get_user_by_light_talent(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.light_talent >= max))).scalars().all()
        
    async def get_user_by_dark_talent(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.dark_talent >= max))).scalars().all()
        
    async def get_user_by_pk_total_exp(self, max:int) -> List[ClanMembers]:
        async with self.async_maker() as session:
            return (await session.execute(select(ClanMembers).where(ClanMembers.princess_knight_rank_total_exp >= max))).scalars().all()





