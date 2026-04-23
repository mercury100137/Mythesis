"""
信息茧房检测系统 - 主程序入口
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config.settings as cfg
from data.loader import MINDLoader
from data.converter import simple_converter
from metrics.entropy import calculate_entropy, normalized_entropy
from metrics.variety import calculate_variety
from metrics.repeat_rate import repeat_rate
from metrics.fusion import CocoonFusionIndex, CocoonAnalyzer
from detection.sliding_window import SlidingWindow, CocoonTrendDetector, CocoonClassifier
from stat_analysis.stat_tests import AnovaAnalyzer, EffectSizeAnalyzer


def load_data():
    """加载MIND数据集"""
    print("=" * 60)
    print("加载MIND数据集")
    print("=" * 60)

    loader = MINDLoader(cfg.MIND_DEV_DIR)
    news_df, beh_df = loader.load_all()

    print(f"新闻记录: {len(news_df)}")
    print(f"行为记录: {len(beh_df)}")
    print(f"类别数: {news_df['category'].nunique()}")
    print(f"用户数: {beh_df['user_id'].nunique()}")

    return loader, news_df, beh_df


def compute_user_metrics(loader, beh_df, sample_users=100):
    """计算样本用户的茧房指标"""
    print("\n" + "=" * 60)
    print("计算用户茧房指标")
    print("=" * 60)

    users = beh_df['user_id'].unique()[:sample_users]
    results = []

    for user_id in users:
        history = loader.get_user_history(user_id)
        if len(history) < 5:
            continue

        categories = [loader.get_news_category(nid) for nid in history]

        ent = calculate_entropy(categories)
        norm_ent = normalized_entropy(categories)
        variety = calculate_variety(categories)
        repeat = repeat_rate(categories)

        severity = CocoonClassifier.classify(norm_ent, variety, repeat)

        results.append({
            'user_id': user_id,
            'n_history': len(history),
            'entropy': ent,
            'normalized_entropy': norm_ent,
            'variety': variety,
            'repeat_rate': repeat,
            'severity': severity
        })

    df = pd.DataFrame(results)
    print(f"计算了{len(df)}个用户的指标")
    print(f"\n茧房严重程度分布:")
    print(df['severity'].value_counts())

    return df


def analyze_trends(loader, beh_df):
    """分析茧房随时间的变化趋势"""
    print("\n" + "=" * 60)
    print("分析茧房趋势")
    print("=" * 60)

    sample_user = beh_df[beh_df['history'].str.len() > 20]['user_id'].iloc[0]
    print(f"分析用户: {sample_user}")

    history = loader.get_user_history(sample_user)
    categories = [loader.get_news_category(nid) for nid in history]

    window = SlidingWindow(window_size=cfg.SLIDING_WINDOW_SIZE, step_size=3)

    n = len(categories)
    timestamps = pd.date_range('2019-11-01', periods=n, freq='D').tolist()
    timestamps_str = [str(t) for t in timestamps]

    windows = window.create_windows(timestamps_str, categories)

    print(f"创建了{len(windows)}个时间窗口")

    detector = CocoonTrendDetector()
    entropy_series = []
    variety_series = []
    repeat_series = []

    for w in windows:
        cats = w['categories']
        entropy_series.append(normalized_entropy(cats))
        variety_series.append(calculate_variety(cats))
        repeat_series.append(repeat_rate(cats))

    result = detector.detect_cocoon(entropy_series, variety_series, repeat_series)
    print(f"\n茧房检测结果:")
    print(f"  检测到茧房: {result['cocoon_detected']}")
    print(f"  严重程度: {result['severity']}")
    print(f"  信号: {result['signals']}")
    print(f"  熵趋势斜率: {result['entropy_trend']['slope']:.4f}")

    return windows, result


def simulate_algorithm_comparison():
    """模拟不同推荐算法的茧房指数对比"""
    print("\n" + "=" * 60)
    print("模拟算法茧房指数对比")
    print("=" * 60)

    algorithms = cfg.ALGORITHMS
    n_users = 100

    np.random.seed(42)
    results = []

    for alg in algorithms:
        base = np.random.uniform(0.3, 0.7)
        indices = np.random.normal(base, 0.15, n_users)
        indices = np.clip(indices, 0, 1)

        for idx in indices:
            results.append({
                'algorithm': alg,
                'cocoon_index': idx,
                'entropy': 1 - idx * np.random.uniform(0.8, 1.2),
                'variety': int((1 - idx) * 10 + np.random.uniform(1, 5)),
                'repeat_rate': idx * np.random.uniform(0.8, 1.2)
            })

    df = pd.DataFrame(results)

    anova = AnovaAnalyzer()
    groups = df.groupby('algorithm')['cocoon_index'].apply(list).to_dict()
    anova_result = anova.test(groups)

    print(f"ANOVA结果:")
    print(f"  F统计量: {anova_result.f_statistic:.4f}")
    print(f"  p值: {anova_result.p_value:.4f}")
    print(f"  效应量: {anova_result.effect_size:.4f}")

    effect = EffectSizeAnalyzer()
    ref_groups = df.groupby('algorithm')['cocoon_index'].apply(list).to_dict()
    sizes = effect.compare_pairs(ref_groups, reference='NRMS')

    print(f"\n与NRMS的效应量对比:")
    for s in sorted(sizes, key=lambda x: abs(x.cohens_d), reverse=True)[:3]:
        print(f"  {s.group2}: d={s.cohens_d:.3f} ({s.interpretation})")

    return df


def main():
    parser = argparse.ArgumentParser(description='信息茧房检测系统')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['data', 'metrics', 'trends', 'analysis', 'full'],
                        help='运行模式')
    parser.add_argument('--sample', type=int, default=100, help='样本用户数')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("信息茧房检测系统")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    if args.mode in ['data', 'full']:
        loader, news_df, beh_df = load_data()

    if args.mode in ['metrics', 'full']:
        if 'loader' not in dir():
            loader, news_df, beh_df = load_data()
        metrics_df = compute_user_metrics(loader, beh_df, sample_users=args.sample)
        metrics_df.to_csv(cfg.REPORT_DIR + '/user_metrics.csv', index=False)
        print(f"指标已保存到 {cfg.REPORT_DIR}/user_metrics.csv")

    if args.mode in ['trends', 'full']:
        if 'loader' not in dir():
            loader, news_df, beh_df = load_data()
        windows, trend_result = analyze_trends(loader, beh_df)

    if args.mode in ['analysis', 'full']:
        algo_df = simulate_algorithm_comparison()
        algo_df.to_csv(cfg.REPORT_DIR + '/algorithm_comparison.csv', index=False)
        print(f"算法对比已保存到 {cfg.REPORT_DIR}/algorithm_comparison.csv")

    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
