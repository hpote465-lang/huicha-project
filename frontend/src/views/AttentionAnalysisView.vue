<template>
  <div class="space-y-6 animate-fade-in">
    <PageHeader title="注意力分析" subtitle="专注度分布、四档等级构成与注意力分散事件追溯">
      <template #actions>
        <select v-model="eventFilter" class="input-primary !w-auto !py-2 !text-[13px]">
          <option value="all">全部事件</option>
          <option value="gaze">视线偏移</option>
          <option value="low">持续低专注度</option>
        </select>
        <button class="btn-outline !px-3.5 !py-2" @click="exportCsv">
          <el-icon class="mr-1"><Download /></el-icon>导出事件
        </button>
      </template>
    </PageHeader>

    <!-- 指标卡 -->
    <div class="grid gap-4 grid-cols-2 lg:grid-cols-4">
      <div v-for="s in summary" :key="s.label" class="card !p-0">
        <div class="p-5">
          <div class="text-xs text-gray-400">{{ s.label }}</div>
          <div class="mt-1 flex items-baseline gap-1">
            <span class="text-2xl font-bold num" :style="{ color: s.color }">{{ s.value }}</span>
            <span class="text-xs text-gray-400">{{ s.unit }}</span>
          </div>
          <div class="mt-2 text-[11px] text-gray-400">{{ s.hint }}</div>
        </div>
      </div>
    </div>

    <div class="grid gap-6" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr)">
      <!-- 专注度分布直方图 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">专注度分布</h2>
          <span class="ml-auto text-xs text-gray-400">按学生逐帧统计</span>
        </div>
        <div class="p-6">
          <v-chart :option="histOption" autoresize style="height:260px" />
        </div>
      </section>

      <!-- 四档等级占比 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">专注度等级构成</h2>
          <span class="ml-auto text-xs text-gray-400">优 / 良 / 中 / 差</span>
        </div>
        <div class="p-6">
          <v-chart :option="pieOption" autoresize style="height:260px" />
        </div>
      </section>
    </div>

    <!-- 事件按人统计 -->
    <section class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">注意力分散高发对象</h2>
        <span class="ml-auto text-xs text-gray-400">按事件累计次数排序</span>
      </div>
      <div class="p-6">
        <div class="grid gap-3" style="grid-template-columns:repeat(auto-fill,minmax(200px,1fr))">
          <div v-for="p in topPersons" :key="p.name"
               class="rounded-xl border border-gray-100 bg-gray-50/60 px-4 py-3">
            <div class="flex items-center justify-between">
              <span class="text-sm font-medium text-gray-800">{{ p.name }}</span>
              <span class="badge badge-warning">{{ p.count }} 次</span>
            </div>
            <div class="mt-2 h-1.5 rounded-full bg-gray-200 overflow-hidden">
              <span class="block h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-400"
                    :style="{ width: p.pct + '%' }"></span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- 完整事件表 -->
    <section class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">注意力分散事件明细</h2>
        <span class="badge badge-info">{{ filtered.length }} 条</span>
        <span class="ml-auto text-xs text-gray-400">证据值：视线偏移为偏转角(°)，持续低专注度为专注度分值</span>
      </div>

      <div v-if="!filtered.length" class="py-16 text-center">
        <div class="w-14 h-14 mx-auto mb-4 rounded-2xl bg-gray-100 flex items-center justify-center">
          <el-icon class="text-2xl text-gray-300"><Select /></el-icon>
        </div>
        <div class="text-gray-400 text-sm">当前筛选条件下没有事件</div>
        <div class="text-gray-300 text-xs mt-1">课堂秩序良好，继续保持</div>
      </div>

      <div v-else>
        <div class="tbl-row !py-2 bg-gray-50/70 text-xs text-gray-500 font-medium"
             style="grid-template-columns:90px 1.2fr 150px 120px 1fr">
          <span>时刻</span><span>目标</span><span>事件类型</span><span>证据值</span><span>说明</span>
        </div>
        <div v-for="(e, i) in filtered" :key="i" class="tbl-row"
             style="grid-template-columns:90px 1.2fr 150px 120px 1fr">
          <span class="font-mono text-xs text-gray-400">{{ e.t }}</span>
          <span class="font-medium text-gray-800">{{ e.name }}
            <span class="ml-2 font-mono text-xs text-gray-400">{{ e.id }}</span></span>
          <span><span class="badge" :class="e.source === 'gaze' ? 'badge-warning' : 'badge-info'">{{ e.label }}</span></span>
          <span class="font-mono text-xs text-gray-700">{{ e.value }}</span>
          <span class="text-xs text-gray-500">{{ explain(e) }}</span>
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
import { store, avgAttention } from '../data/store'
import { LEVELS } from '../data/mock'
import { config } from '../data/config'

const eventFilter = ref('all')

const filtered = computed(() =>
  (store.events || []).filter(e => eventFilter.value === 'all' || e.source === eventFilter.value))

const explain = e => e.source === 'gaze'
  ? '头部视线偏转角超过标定门限，注意力转向讲台之外'
  : '专注度综合分连续低于门限并累计超时长'

const summary = computed(() => {
  const ps = store.people.filter(p => p.present)
  const avg = avgAttention.value
  const lv = avg > 0.72 ? 0 : avg > 0.45 ? 1 : avg > 0.28 ? 2 : 3
  const gaze = filtered.value.filter(e => e.source === 'gaze').length
  const low = filtered.value.filter(e => e.source === 'low').length
  const passRate = ps.length
    ? ps.filter(p => p.attention >= config.attentionGate).length / ps.length
    : 0
  return [
    { label: '全班平均专注度', value: (avg * 100).toFixed(1), unit: ' 分',
      color: LEVELS[lv].color, hint: `当前等级「${LEVELS[lv].name}」` },
    { label: '视线偏移事件', value: gaze, unit: ' 次',
      color: '#d97706', hint: '第一路判定：视线偏转角超门限' },
    { label: '持续低专注度事件', value: low, unit: ' 次',
      color: '#7c3aed', hint: '第二路判定：综合分连续低于门限' },
    { label: '专注度达标率', value: (passRate * 100).toFixed(1), unit: '%',
      color: '#0284c7', hint: `综合分 ≥ ${config.attentionGate} 的学生占比` }
  ]
})

/** 直方图：按 0.1 分箱统计全班学生当前专注度 */
const histOption = computed(() => {
  const bins = new Array(10).fill(0)
  store.people.filter(p => p.present).forEach(p => {
    const i = Math.min(9, Math.floor(p.attention * 10))
    bins[i]++
  })
  const labels = bins.map((_, i) => `${(i * 0.1).toFixed(1)}`)
  return {
    grid: { left: 46, right: 20, top: 24, bottom: 34 },
    tooltip: { trigger: 'axis', formatter: p => `专注度 ${p[0].axisValue} ~ ${(Number(p[0].axisValue) + 0.1).toFixed(1)}<br/>${p[0].value} 人` },
    xAxis: {
      type: 'category', data: labels,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      axisLine: { lineStyle: { color: '#e2e8f0' } }
    },
    yAxis: {
      type: 'value', name: '人数',
      nameTextStyle: { color: '#94a3b8', fontSize: 11 },
      axisLabel: { color: '#94a3b8', fontSize: 11 },
      splitLine: { lineStyle: { color: '#f1f5f9' } }
    },
    series: [{
      type: 'bar', barWidth: '68%',
      data: bins.map((v, i) => ({
        value: v,
        itemStyle: {
          borderRadius: [5, 5, 0, 0],
          color: i >= 7 ? '#34d399' : i >= 4 ? '#38bdf8' : i >= 2 ? '#fbbf24' : '#fb7185'
        }
      })),
      label: { show: true, position: 'top', fontSize: 10, color: '#94a3b8' }
    }]
  }
})

const pieOption = computed(() => {
  const ps = store.people.filter(p => p.present)
  const c = [0, 0, 0, 0]
  ps.forEach(p => {
    const a = p.attention
    c[a > 0.72 ? 0 : a > 0.45 ? 1 : a > 0.28 ? 2 : 3]++
  })
  return {
    tooltip: { trigger: 'item', formatter: '{b}：{c} 人（{d}%）' },
    legend: { bottom: 0, textStyle: { fontSize: 11 } },
    color: LEVELS.map(l => l.color),
    series: [{
      type: 'pie', radius: ['46%', '70%'], center: ['50%', '44%'],
      avoidLabelOverlap: true,
      itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 2 },
      label: { show: false },
      data: LEVELS.map((l, i) => ({ name: l.name, value: c[i] }))
    }]
  }
})

const topPersons = computed(() => {
  const m = {}
  ;(store.events || []).forEach(e => { m[e.name] = (m[e.name] || 0) + 1 })
  const arr = Object.entries(m).map(([name, count]) => ({ name, count }))
  const max = Math.max(1, ...arr.map(a => a.count))
  return arr.sort((a, b) => b.count - a.count).slice(0, 8)
    .map(a => ({ ...a, pct: a.count / max * 100 }))
})

function exportCsv () {
  const head = '时刻,姓名,目标ID,事件类型,证据值\n'
  const rows = filtered.value.map(e => [e.t, e.name, e.id, e.label, e.value].join(',')).join('\n')
  const blob = new Blob(['﻿' + head + rows], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = '慧察_注意力分散事件.csv'
  a.click()
}
</script>
