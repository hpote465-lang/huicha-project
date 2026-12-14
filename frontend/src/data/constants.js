export const BEHAVIORS = [
  '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
  '举右手高', '举左手高', '起立', '抬手', '右转身',
  '左转身', '右转头', '左转头', '上课睡觉', '严重低头'
]
export const TRAINED_BEHAVIOR_IDS = [1, 7, 8]

/** 12 类实验模型覆盖的真实类别 ID（与权重内 class_ids 一致） */
export const EXPERIMENT_BEHAVIOR_IDS = [0, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14]

/** 12 类细分类配色：与 3 类主色统一使用，界面合并展示、不标注来源 */
export const EXP_BEHAVIOR_COLORS = {
  0: '#6B8F71',  // 正常坐姿
  2: '#9A6FB0',  // 伸懒腰
  3: '#C2703D',  // 举右手低
  4: '#D89A6A',  // 举左手低
  5: '#A8442E',  // 举右手高
  6: '#C86A5A',  // 举左手高
  9: '#4E7CA1',  // 右转身
  10: '#7BA3C4', // 左转身
  11: '#5E8C61', // 右转头
  12: '#8FB08A', // 左转头
  13: '#7A6C9E', // 上课睡觉
  14: '#B04A3A'  // 严重低头
}

/** 专注度四档：绿 → 橄榄 → 赭 → 朱砂，与 tailwind 的 lv0–lv3 一致 */
export const LEVELS = [
  { name: '优', color: '#2A7A5C' },
  { name: '良', color: '#7FA650' },
  { name: '中', color: '#C08A2E' },
  { name: '差', color: '#C8452C' }
]

/** 三类已训练行为的固定配色，画面叠加层与统计图共用 */
export const BEHAVIOR_COLORS = {
  1: '#2A7A5C', // 低头写字
  7: '#B8862B', // 起立
  8: '#2F5D8A'  // 抬手
}
export const BEHAVIOR_FALLBACK = '#5A6B63'

/** 图表统一色：折线/柱用墨绿，网格用细线，坐标文字用次级墨色 */
export const CHART = {
  ink: '#15211C',
  ink2: '#5A6B63',
  ink3: '#8A978F',
  line: '#DDE3DC',
  grid: '#EDF1EC',
  series: '#2A6350',
  seriesSoft: 'rgba(42,99,80,.10)',
  gate: '#B8862B',
  alert: '#C8452C'
}
