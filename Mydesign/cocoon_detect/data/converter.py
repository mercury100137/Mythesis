"""
MIND转RecBole格式
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
from cocoon_detect import config as cfg


class MINDToRecBoleConverter:
    """将MIND数据转换为RecBole格式"""

    def __init__(self, mind_dir: str):
        self.mind_dir = Path(mind_dir)
        self.news_df = None
        self.behaviors_df = None
        self.output_dir = Path(mind_dir) / "recbole_format"
        self.output_dir.mkdir(exist_ok=True)

    def load_data(self):
        """加载MIND数据"""
        from ..data.loader import MINDLoader
        loader = MINDLoader(str(self.mind_dir))
        self.news_df, self.behaviors_df = loader.load_all()
        return self.news_df, self.behaviors_df

    def create_interactions(self) -> pd.DataFrame:
        """创建交互数据，每条点击记录算一次交互"""
        interactions = []
        for _, row in self.behaviors_df.iterrows():
            user_id = row['user_id']
            if pd.notna(row['history']):
                for news_id in str(row['history']).split():
                    interactions.append({
                        'user_id': user_id,
                        'item_id': news_id,
                        'rating': 1.0,
                        'timestamp': self._parse_timestamp(row['time'])
                    })
        return pd.DataFrame(interactions)

    def _parse_timestamp(self, time_str: str) -> float:
        """时间字符串转时间戳"""
        try:
            return pd.to_datetime(time_str).timestamp()
        except:
            return 0.0

    def create_users(self, interactions: pd.DataFrame) -> pd.DataFrame:
        """创建用户表"""
        users = interactions[['user_id']].drop_duplicates()
        users['user_id'] = users['user_id'].astype(str)
        return users

    def create_items(self) -> pd.DataFrame:
        """创建物品表，包含类别"""
        items = self.news_df[['news_id', 'category']].copy()
        items.columns = ['item_id', 'category']
        items['item_id'] = items['item_id'].astype(str)
        items['category'] = items['category'].fillna('unknown')
        return items

    def convert(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """执行转换"""
        print("加载MIND数据...")
        self.load_data()
        print("创建交互记录...")
        interactions = self.create_interactions()
        print("创建用户表...")
        users = self.create_users(interactions)
        print("创建物品表...")
        items = self.create_items()
        print(f"保存到{self.output_dir}...")
        interactions.to_csv(self.output_dir / 'train.inter', sep='\t', index=False)
        users.to_csv(self.output_dir / 'user.yaml', sep='\t', index=False)
        items.to_csv(self.output_dir / 'item.yaml', sep='\t', index=False)
        print(f"转换完成: {len(interactions)}条交互, {len(users)}个用户, {len(items)}个物品")
        return interactions, users, items

    def create_category_mapping(self) -> Dict[str, int]:
        """创建类别到索引的映射"""
        categories = self.news_df['category'].unique()
        return {cat: i for i, cat in enumerate(categories)}


def simple_converter(mind_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """简单转换，用于快速测试"""
    from ..data.loader import MINDLoader
    loader = MINDLoader(mind_dir)
    loader.load_all()
    interactions = []
    for _, row in loader.behaviors_df.iterrows():
        user_id = row['user_id']
        if pd.notna(row['history']):
            for news_id in str(row['history']).split():
                interactions.append({
                    'user_id': user_id,
                    'item_id': news_id,
                    'rating': 1.0
                })
    interactions_df = pd.DataFrame(interactions)
    items = loader.news_df[['news_id', 'category']].copy()
    items.columns = ['item_id', 'category']
    return interactions_df, items
