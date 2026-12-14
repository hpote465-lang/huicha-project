<template>
  <div class="space-y-6">
    <PageHeader title="课堂行为统计" subtitle="课堂行为类别的实时人数与累计占比">
      <template #actions>
        <span class="tag">当前视频会话累计</span>
        <button class="btn btn-line" @click="exportCsv">
          <el-icon><Download /></el-icon>导出明细
        </button>
      </template>
    </PageHeader>

    <div class="grid grid-cols-1 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] gap-6 items-start">
      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">各行为类别平均专注度</h2>
          <span class="panel-hint">柱长为样本占比，圆点为平均专注度</span>
        </div>
        <div class="panel-body">
          <v-chart :option="barOption" autoresize style="height:300px" />
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">当前行为快照</h2>
          <span class="panel-hint">{{ timeline.length }} 个匿名目标</span>
        </div>
        <div class="panel-body">
          <p v-if="!timeline.length" class="py-6 text-center text-[13px] text-ink-3">暂未捕捉到在场目标</p>
          <ul v-else class="divide-y divide-line-soft">
            <li v-for="(t, i) in timeline" :key="i" class="flex items-center gap-3 py-2.5 text-[13px]">
              <i class="w-2 h-2 rounded-[2px] shrink-0" :style="{ background: t.color }"></i>
              <span class="num font-medium text-ink w-16 truncate">{{ t.person }}</span>
              <span class="text-ink flex-1 truncate">{{ t.name }}</span>
              <span class="num text-ink-2">专注度 {{ t.attention }}</span>
              <span class="num text-[12px] text-ink-3 w-12 text-right">{{ t.time }}</span>
            </li>
          </ul>
        </div>
      </section>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">行为类别明细</h2>
        <span class="tag">累计 {{ totalFrames }} 帧</span>
        <span class="panel-hint">点击行可标记该类行为</span>
      </div>

      <div class="overflow-x-auto">
        <div class="min-w-[720px]">
          <div class="tbl-head" style="grid-template-columns:56px 1.4fr 110px 140px 1fr">
            <span>ID</span><span>行为类别</span><span>样本占比</span><span>平均专注度</span><span>占比分布</span>
          </div>
          <div v-for="b in detail" :key="b.id" class="tbl-row cursor-pointer"
               :class="b.picked ? 'bg-board-50' : ''"
               style="grid-template-columns:56px 1.4fr 110px 140px 1fr"
               @click="toggleFilter(b.id)">
            <span class="num text-[12px] text-ink-3">{{ String(b.id).padStart(2, '0') }}</span>
            <span class="font-medium text-ink flex items-center gap-2">
              {{ b.name }}
              <span v-if="b.picked" class="tag tag-ok">已选</span>
            </span>
            <span class="num text-ink">{{ b.pct.toFixed(1) }}%</span>
            <span class="flex items-center gap-2">
              <span class="num text-ink w-9">{{ b.avg.toFixed(2) }}</span>
              <span class="bar-track flex-1">
                <span class="bar-fill" :style="{ width: (b.avg * 100) + '%', background: attColor(b.avg) }"></span>
              </span>
            </span>
            <span class="bar-track">
              <span class="bar-fill" :style="{ width: Math.min(b.pct * 2.6, 100) + '%', background: CHART.series }"></span>
            </span>
          </div>
        </div>
      </div>
    </section>

  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { Download } from '@element-plus/icons-vue'
import { VChart } from '../echarts'
import PageHeader from '../components/PageHeader.vue'
import { store, mergedBehCount } from '../data/store'
import { BEHAVIORS, LEVELS, CHART } from '../data/constants'

const picked = ref(null)

const attColor = v => v > 0.72 ? LEVELS[0].color : v > 0.45 ? LEVELS[1].color : v > 0.28 ? LEVELS[2].color : LEVELS[3].color

/** 合并计数：1/7/8 主模型，其余 12 类实验模型（关闭时为 0）；界面不区分来源 */
const totalFrames = computed(() => mergedBehCount().reduce((a, b) => a + b, 0))

/** 明细：占比 + 该行为下的平均专注度（用当前在场学生该行为的专注度近似） */
const detail = computed(() => {
  const cnt = mergedBehCount()
  const total = totalFrames.value || 1
  return cnt.map((v, i) => {
    const isMain = i === 1 || i === 7 || i === 8
    const persons = store.people.filter(p => p.present
      && (isMain ? p.behavior === i : p.behavior_exp === i))
    const avg = persons.length
      ? persons.reduce((a, p) => a + p.attention, 0) / persons.length
      : 0
    return { id: i, name: BEHAVIORS[i], pct: v / total * 100, avg, picked: picked.value === i }
  }).filter(b => b.pct > 0).sort((a, b) => b.pct - a.pct)
})

/** 当前行为快照：所有目标共享同一真实视频时刻，不虚构历史切换。 */
const timeline = computed(() => {
  const t = store.history.length ? Number(store.history[store.history.length - 1].t || 0) : 0
  const sec = Math.floor(t % 60)
  const min = Math.floor(t / 60)
  return store.people.filter(p => p.present).slice(0, 6).map(p => ({
    name: BEHAVIORS[p.behavior],
    color: attColor(p.attention),
    time: `${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}`,
    person: p.track_id, attention: Number(p.attention).toFixed(2)
  }))
})

const barOption = computed(() => {
  const rows = detail.value.slice(0, 10)
  return {
    grid: { left: 90, right: 56, top: 28, bottom: 28 },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: {
      data: ['样本占比', '平均专注度'], right: 0, top: 0,
      textStyle: { fontSize: 12, color: CHART.ink2 }, itemWidth: 10, itemHeight: 10
    },
    xAxis: {
      type: 'value',
      axisLabel: { color: CHART.ink3, fontSize: 11 },
      splitLine: { lineStyle: { color: CHART.grid } }
    },
    yAxis: {
      type: 'category',
      data: rows.map(r => r.name).reverse(),
      axisLabel: { color: CHART.ink2, fontSize: 12 },
      axisLine: { lineStyle: { color: CHART.line } },
      axisTick: { show: false }
    },
    series: [
      {
        name: '样本占比', type: 'bar', barWidth: 12,
        data: rows.map(r => +r.pct.toFixed(1)).reverse(),
        itemStyle: { borderRadius: [0, 2, 2, 0], color: CHART.series },
        label: { show: true, position: 'right', formatter: '{c}%', fontSize: 11, color: CHART.ink3 }
      },
      {
        name: '平均专注度', type: 'scatter', symbolSize: 9,
        data: rows.map(r => [+r.avg.toFixed(2), r.name]).reverse(),
        itemStyle: { color: CHART.gate }
      }
    ]
  }
})

function toggleFilter (id) { picked.value = picked.value === id ? null : id }

function exportCsv () {
  const head = '行为ID,行为类别,样本占比(%),平均专注度\n'
  const rows = detail.value.map(b => `${b.id},${b.name},${b.pct.toFixed(2)},${b.avg.toFixed(3)}`).join('\n')
  const blob = new Blob(['﻿' + head + rows], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = '慧察_课堂行为统计.csv'
  a.click()
}
</script>
