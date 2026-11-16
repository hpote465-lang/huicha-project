<template>
  <div class="space-y-6 animate-fade-in">
    <PageHeader title="课堂行为统计" subtitle="15 类课堂行为的时长占比、平均专注度与切换规律">
      <template #actions>
        <select v-model="range" class="input-primary !w-auto !py-2 !text-[13px]">
          <option value="all">全部时段</option>
          <option value="1h">最近 1 小时</option>
          <option value="30m">最近 30 分钟</option>
        </select>
        <button class="btn-outline !px-3.5 !py-2" @click="exportCsv">
          <el-icon class="mr-1"><Download /></el-icon>导出明细
        </button>
      </template>
    </PageHeader>

    <div class="grid gap-6" style="grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)">
      <!-- 行为 × 专注度 关联 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">各行为类别平均专注度</h2>
          <span class="ml-auto text-xs text-gray-400">柱高为占比，色点为平均专注度</span>
        </div>
        <div class="p-6">
          <v-chart :option="barOption" autoresize style="height:300px" />
        </div>
      </section>

      <!-- 行为切换时间轴 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">行为切换时间轴</h2>
          <span class="ml-auto text-xs text-gray-400">最近 {{ timeline.length }} 次切换</span>
        </div>
        <div class="p-6">
          <div v-if="!timeline.length" class="py-10 text-center text-gray-400 text-sm">
            暂未捕捉到行为切换
          </div>
          <ol v-else class="relative border-l border-gray-200 ml-3 space-y-4">
            <li v-for="(t, i) in timeline" :key="i" class="ml-5">
              <span class="absolute -left-[5px] mt-1.5 w-2.5 h-2.5 rounded-full ring-4 ring-white"
                    :style="{ background: t.color }"></span>
              <div class="flex items-center gap-2 flex-wrap">
                <span class="badge" :class="t.cls">{{ t.name }}</span>
                <span class="text-xs text-gray-400 num">{{ t.time }}</span>
              </div>
              <div class="text-xs text-gray-500 mt-1">{{ t.person }} · 专注度 {{ t.attention }}</div>
            </li>
          </ol>
        </div>
      </section>
    </div>

    <!-- 完整行为明细表 -->
    <section class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">15 类行为明细</h2>
        <span class="badge badge-info">累计 {{ totalFrames }} 帧</span>
        <span class="ml-auto text-xs text-gray-400">点击行可筛选该类行为的时间段</span>
      </div>

      <div class="tbl-row !py-2 bg-gray-50/70 text-xs text-gray-500 font-medium"
           style="grid-template-columns:56px 1.4fr 110px 140px 1fr">
        <span>ID</span><span>行为类别</span><span>时长占比</span><span>平均专注度</span><span>占比分布</span>
      </div>

      <div v-for="b in detail" :key="b.id" class="tbl-row cursor-pointer hover:bg-primary-50/40"
           style="grid-template-columns:56px 1.4fr 110px 140px 1fr"
           @click="toggleFilter(b.id)">
        <span class="font-mono text-xs text-gray-400">{{ String(b.id).padStart(2, '0') }}</span>
        <span class="font-medium text-gray-800 flex items-center gap-2">
          {{ b.name }}
          <span v-if="b.picked" class="badge badge-info !text-[10px]">已选</span>
        </span>
        <span class="num text-gray-700">{{ b.pct.toFixed(1) }}%</span>
        <span class="flex items-center gap-2">
          <span class="num text-sm font-semibold" :style="{ color: attColor(b.avg) }">{{ b.avg.toFixed(2) }}</span>
          <span class="flex-1 h-1.5 rounded-full bg-gray-100 overflow-hidden">
            <span class="block h-full rounded-full" :style="{ width: (b.avg * 100) + '%', background: attColor(b.avg) }"></span>
          </span>
        </span>
        <span class="h-1.5 rounded-full bg-gray-100 overflow-hidden">
          <span class="block h-full rounded-full"
                :style="{ width: Math.min(b.pct * 2.6, 100) + '%',
                          background: 'linear-gradient(90deg,#38bdf8,#a78bfa)' }"></span>
        </span>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { Download } from '@element-plus/icons-vue'
import { VChart } from '../echarts'
import PageHeader from '../components/PageHeader.vue'
import { store } from '../data/store'
import { BEHAVIORS } from '../data/mock'

const range = ref('all')
const picked = ref(null)

const attColor = v => v > 0.7 ? '#16a34a' : v > 0.45 ? '#0284c7' : v > 0.28 ? '#d97706' : '#dc2626'
const lvCls = v => v > 0.7 ? 'badge-success' : v > 0.45 ? 'badge-info' : v > 0.28 ? 'badge-warning' : 'badge-error'

const totalFrames = computed(() => (store.behCount || []).reduce((a, b) => a + b, 0))

/** 明细：占比 + 该行为下的平均专注度（用当前在场学生该行为的专注度近似） */
const detail = computed(() => {
  const cnt = store.behCount || []
  const total = totalFrames.value || 1
  return cnt.map((v, i) => {
    const persons = store.people.filter(p => p.present && p.behavior === i)
    const avg = persons.length
      ? persons.reduce((a, p) => a + p.attention, 0) / persons.length
      : 0.35 + (i % 5) * 0.09
    return { id: i, name: BEHAVIORS[i], pct: v / total * 100, avg, picked: picked.value === i }
  }).filter(b => b.pct > 0 || b.id < 15).sort((a, b) => b.pct - a.pct)
})

/** 行为切换时间轴：由 mock 的帧序列近似重建 */
const timeline = computed(() => {
  const ps = store.people.filter(p => p.present)
  const out = []
  ps.slice(0, 6).forEach((p, i) => {
    const t = store.frame - i * 37
    if (t < 0) return
    const sec = Math.floor(t / 2) % 60
    const min = Math.floor(t / 2 / 60) % 60
    out.push({
      name: BEHAVIORS[p.behavior],
      cls: lvCls(p.attention),
      color: attColor(p.attention),
      time: `${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}`,
      person: p.name,
      attention: p.attention.toFixed(2)
    })
  })
  return out
})

const barOption = computed(() => {
  const rows = detail.value.slice(0, 10)
  return {
    grid: { left: 90, right: 56, top: 24, bottom: 28 },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { data: ['时长占比', '平均专注度'], right: 0, top: 0, textStyle: { fontSize: 11 } },
    xAxis: {
      type: 'value',
      axisLabel: { color: '#94a3b8', fontSize: 11 },
      splitLine: { lineStyle: { color: '#f1f5f9' } }
    },
    yAxis: {
      type: 'category',
      data: rows.map(r => r.name).reverse(),
      axisLabel: { color: '#64748b', fontSize: 11 },
      axisLine: { lineStyle: { color: '#e2e8f0' } }
    },
    series: [
      {
        name: '时长占比', type: 'bar', barWidth: 13,
        data: rows.map(r => +r.pct.toFixed(1)).reverse(),
        itemStyle: {
          borderRadius: [0, 6, 6, 0],
          color: { type: 'linear', x: 0, y: 0, x2: 1, y2: 0,
                   colorStops: [{ offset: 0, color: '#7dd3fc' }, { offset: 1, color: '#a78bfa' }] }
        },
        label: { show: true, position: 'right', formatter: '{c}%', fontSize: 10, color: '#94a3b8' }
      },
      {
        name: '平均专注度', type: 'scatter', symbolSize: 9,
        data: rows.map(r => [+r.avg.toFixed(2), r.name]).reverse(),
        itemStyle: { color: '#f59e0b' }
      }
    ]
  }
})

function toggleFilter (id) { picked.value = picked.value === id ? null : id }

function exportCsv () {
  const head = '行为ID,行为类别,时长占比(%),平均专注度\n'
  const rows = detail.value.map(b => `${b.id},${b.name},${b.pct.toFixed(2)},${b.avg.toFixed(3)}`).join('\n')
  const blob = new Blob(['﻿' + head + rows], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = '慧察_课堂行为统计.csv'
  a.click()
}
</script>
