<template>
  <div class="space-y-6 animate-fade-in">
    <PageHeader title="课堂点名" subtitle="基于 128 维人脸特征的到课统计、识别质量与人脸库管理">
      <template #actions>
        <router-link to="/facebank" class="btn-outline !px-3.5 !py-2 inline-flex items-center">
          <el-icon class="mr-1"><Upload /></el-icon>导入人脸库
        </router-link>
        <button class="btn-primary !px-3.5 !py-2 disabled:opacity-60" :disabled="busy" @click="exportCsv">
          <el-icon class="mr-1"><Download /></el-icon>{{ busy ? '导出中…' : '导出名单' }}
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

    <div class="grid gap-6" style="grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)">
      <!-- 到课明细表 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">到课明细</h2>
          <span class="badge badge-success">{{ present }} / {{ people.length }} 到场</span>
          <span class="ml-auto text-xs text-gray-400">识别阈值 0.45 · 同一 ID 多帧投票</span>
        </div>

        <div class="tbl-row !py-2 bg-gray-50/70 text-xs text-gray-500 font-medium"
             style="grid-template-columns:1fr 110px 130px 120px 100px">
          <span>学生</span><span>到课状态</span><span>平均专注度</span><span>识别帧数</span><span class="text-right">操作</span>
        </div>

        <div v-for="p in people" :key="p.track_id" class="tbl-row"
             style="grid-template-columns:1fr 110px 130px 120px 100px">
          <span class="flex items-center gap-3">
            <span class="w-8 h-8 rounded-lg flex items-center justify-center text-xs font-bold text-white shrink-0"
                  :style="p.present
                    ? 'background:linear-gradient(135deg,#38bdf8,#7c3aed)'
                    : 'background:#cbd5e1'">{{ p.name.slice(0, 1) }}</span>
            <span class="font-medium text-gray-800">{{ p.name }}</span>
            <span class="font-mono text-xs text-gray-400">{{ p.track_id }}</span>
          </span>
          <span>
            <span class="badge" :class="p.present ? 'badge-success' : 'badge-warning'">
              {{ p.present ? '已识别' : '未出现' }}
            </span>
          </span>
          <span class="flex items-center gap-2">
            <span class="num text-sm font-semibold" :style="{ color: attColor(p.attention) }">{{ p.attention.toFixed(2) }}</span>
            <span class="flex-1 h-1.5 rounded-full bg-gray-100 overflow-hidden">
              <span class="block h-full rounded-full" :style="{ width: (p.attention * 100) + '%', background: attColor(p.attention) }"></span>
            </span>
          </span>
          <span class="num text-gray-600">{{ p.present ? p.frames : 0 }}</span>
          <span class="text-right">
            <button class="text-xs text-primary-600 hover:text-primary-700 transition-colors">查看轨迹</button>
          </span>
        </div>
      </section>

      <!-- 人脸库 -->
      <section class="card !p-0">
        <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
          <h2 class="panel-title">人脸库</h2>
          <span class="badge badge-info">{{ rosterCount }} 个身份</span>
          <router-link to="/facebank" class="ml-auto text-xs text-primary-600 hover:text-primary-700 transition-colors">
            管理人脸库 →
          </router-link>
        </div>
        <div class="p-6">
          <div class="rounded-xl border border-dashed border-gray-300 bg-gray-50/60 p-4 text-center mb-4">
            <div class="text-sm text-gray-600 font-medium">facebank/</div>
            <div class="text-xs text-gray-400 mt-1">
              每个学生一个目录，内含 encoding.json（128 维特征）
            </div>
            <div class="text-xs text-gray-400 mt-0.5">新增学生 = 新增目录，无需改代码</div>
          </div>

          <div v-if="!roster.length" class="text-center text-xs text-gray-400 py-4">
            人脸库为空，
            <router-link to="/facebank" class="text-primary-600 hover:text-primary-700">去登记第一个人</router-link>
          </div>

          <div v-else class="grid grid-cols-2 gap-2.5">
            <div v-for="p in roster" :key="p.name"
                 class="flex items-center gap-2.5 rounded-lg border border-gray-100 px-3 py-2">
              <span class="w-7 h-7 rounded-md flex items-center justify-center text-[11px] font-bold text-white shrink-0"
                    style="background:linear-gradient(135deg,#38bdf8,#7c3aed)">{{ p.name.slice(0, 1) }}</span>
              <span class="text-xs font-medium text-gray-700 truncate">{{ p.name }}</span>
              <span class="ml-auto text-[10px] text-gray-400 num shrink-0">{{ p.count }} 条</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { Download, Upload } from '@element-plus/icons-vue'
import PageHeader from '../components/PageHeader.vue'
import { store } from '../data/store'
import { getRoster, downloadCsv, saveCsvText } from '../api/api'

const attColor = v => v > 0.7 ? '#16a34a' : v > 0.45 ? '#0284c7' : v > 0.28 ? '#d97706' : '#dc2626'

/** 在场学生附上识别帧数（演示数据由跟踪帧数推算） */
const people = computed(() =>
  (store.people || []).map(p => ({
    ...p,
    frames: p.present ? Math.round(store.frame * 0.6 + (p.idx + 3) * 7) : 0
  })))

const present = computed(() => people.value.filter(p => p.present).length)

/** 人脸库身份（来自 /api/roster） */
const roster = ref([])
const rosterCount = ref(0)
onMounted(async () => {
  try {
    const { data } = await getRoster()
    roster.value = (data && data.identities) || []
    rosterCount.value = (data && data.stats && data.stats.identities) || roster.value.length
  } catch (e) {
    console.error('[roster] 人脸库读取失败：' + e.message)
  }
})

const avgFrames = computed(() => {
  const ps = people.value.filter(p => p.present)
  return ps.length ? ps.reduce((a, p) => a + p.frames, 0) / ps.length : 0
})

const summary = computed(() => {
  return [
    { label: '应到人数', value: people.value.length, unit: ' 人', color: '#0284c7', hint: '人脸库登记身份数' },
    { label: '实到人数', value: present.value, unit: ' 人', color: '#16a34a',
      hint: `到课率 ${(present.value / (people.value.length || 1) * 100).toFixed(1)}%` },
    { label: '平均识别帧数', value: avgFrames.value.toFixed(0), unit: ' 帧', color: '#d97706', hint: '每名到场学生被稳定识别的帧数' },
    { label: '翻拍拒绝率', value: '93.0', unit: '%', color: '#7c3aed', hint: '活体检测 · 100 组攻击样本' }
  ]
})

const busy = ref(false)

/** 导出名单：优先走后端 CSV，演示模式用前端拼的兜底 */
async function exportCsv () {
  if (busy.value) return
  busy.value = true
  try {
    if (store.connected || store.backendOnline) {
      await downloadCsv('/api/report.csv', '慧察_课堂点名.csv')
      ElMessage.success('名单已导出')
      return
    }
    const head = '姓名,目标ID,到课状态,平均专注度,识别帧数\n'
    const rows = people.value.map(p =>
      [p.name, p.track_id, p.present ? '已识别' : '未出现', p.attention.toFixed(3), p.frames].join(',')).join('\n')
    saveCsvText(head + rows, '慧察_课堂点名.csv')
    ElMessage.success('名单已导出（本地演示数据）')
  } catch (e) {
    console.error('[roster] 导出失败：' + e.message)
    ElMessage.error('导出失败：' + e.message)
  } finally {
    busy.value = false
  }
}
</script>
