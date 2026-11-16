<template>
  <div class="space-y-6 animate-fade-in">
    <PageHeader title="人脸库管理" subtitle="登记、查看与删除学生人脸特征；新增身份 = 新增目录，无需改代码">
      <template #actions>
        <button class="btn-outline !px-3.5 !py-2 disabled:opacity-60" :disabled="busy" @click="reload">
          <el-icon class="mr-1"><Refresh /></el-icon>刷新
        </button>
        <button class="btn-primary !px-3.5 !py-2 disabled:opacity-60" :disabled="busy" @click="openEnroll">
          <el-icon class="mr-1"><Plus /></el-icon>登记人脸
        </button>
      </template>
    </PageHeader>

    <!-- 统计条 -->
    <div class="grid gap-4 grid-cols-2 lg:grid-cols-4">
      <div v-for="s in summary" :key="s.label" class="card !p-0">
        <div class="p-5">
          <div class="text-xs text-gray-400">{{ s.label }}</div>
          <div class="mt-1 flex items-baseline gap-1">
            <span class="text-2xl font-bold num" :style="{ color: s.color }">{{ s.value }}</span>
            <span class="text-xs text-gray-400">{{ s.unit }}</span>
          </div>
          <div class="mt-2 text-[11px] text-gray-400 truncate" :title="s.hint">{{ s.hint }}</div>
        </div>
      </div>
    </div>

    <!-- 登记表单 -->
    <section v-if="showEnroll" class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">登记人脸</h2>
        <span class="ml-auto text-xs text-gray-400">上传正面人脸照片（jpg / png）</span>
      </div>
      <div class="p-6">
        <div class="grid gap-4 sm:grid-cols-[1fr_1fr_auto] items-end">
          <div>
            <label class="text-xs text-gray-500">姓名</label>
            <input v-model="form.name" type="text" class="input-primary mt-1 !text-[13px]"
                   placeholder="例如：张思远" />
          </div>
          <div>
            <label class="text-xs text-gray-500">人脸照片</label>
            <input ref="photoInput" type="file" accept="image/png,image/jpeg"
                   class="input-primary mt-1 !text-[13px] !py-1.5" />
          </div>
          <div class="flex items-center gap-2">
            <button class="btn-primary !px-4 !py-2 disabled:opacity-60" :disabled="busy" @click="submitEnroll">
              {{ busy ? '提交中…' : '提交登记' }}
            </button>
            <button class="btn-outline !px-4 !py-2" @click="showEnroll = false">取消</button>
          </div>
        </div>
        <p class="text-[11px] text-gray-400 mt-3 leading-relaxed">
          ★ 服务器需要安装 <code class="font-mono">face_recognition</code> 才能从照片提取 128 维特征；
          未安装时接口会返回 501 并说明原因。若需免依赖登记，可改用 JSON 方式提交
          已算好的特征向量（<code class="font-mono">POST /api/roster</code>）。
        </p>
      </div>
    </section>

    <!-- 身份列表 -->
    <section class="card !p-0">
      <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
        <h2 class="panel-title">已登记身份</h2>
        <span class="badge badge-info">{{ identities.length }} 个身份</span>
        <span class="ml-auto text-xs text-gray-400" :title="stats.root">根目录：{{ stats.root || '—' }}</span>
      </div>

      <!-- 表头 -->
      <div class="tbl-row !py-2 bg-gray-50/70 text-xs text-gray-500 font-medium"
           style="grid-template-columns:1fr 110px 110px 200px 100px">
        <span>姓名</span><span>特征条数</span><span>维度</span><span>更新时间</span><span class="text-right">操作</span>
      </div>

      <div v-if="!identities.length" class="p-10 text-center text-sm text-gray-400">
        人脸库为空。点击右上角「登记人脸」添加第一个身份。
      </div>

      <div v-for="p in identities" :key="p.name" class="tbl-row"
           style="grid-template-columns:1fr 110px 110px 200px 100px">
        <span class="flex items-center gap-3">
          <span class="w-8 h-8 rounded-lg flex items-center justify-center text-xs font-bold text-white shrink-0"
                style="background:linear-gradient(135deg,#38bdf8,#7c3aed)">{{ p.name.slice(0, 1) }}</span>
          <span class="font-medium text-gray-800">{{ p.name }}</span>
        </span>
        <span class="num text-gray-600">{{ p.count }}</span>
        <span>
          <span class="badge badge-info">{{ p.dim ? p.dim + ' 维' : '—' }}</span>
        </span>
        <span class="num text-xs text-gray-500">{{ formatTime(p.updated) }}</span>
        <span class="text-right">
          <button class="text-xs text-error-600 hover:text-error-700 transition-colors disabled:opacity-50"
                  :disabled="busy" @click="remove(p.name)">删除</button>
        </span>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Refresh } from '@element-plus/icons-vue'
import PageHeader from '../components/PageHeader.vue'
import { getRoster, enrollFace, deleteIdentity } from '../api/api'

const identities = ref([])
const stats = ref({})
const busy = ref(false)
const showEnroll = ref(false)

/* 登记表单 */
const form = ref({ name: '', file: null })
const photoInput = ref(null)

const MODE_TEXT = { dlib: 'dlib 128 维', geometry: '几何描述子 136 维', none: '暂无特征' }

const summary = computed(() => [
  { label: '身份数', value: String(stats.value.identities ?? identities.value.length),
    unit: ' 个', color: '#0284c7', hint: '人脸库中已登记的学生' },
  { label: '特征总数', value: String(stats.value.encodings ?? 0),
    unit: ' 条', color: '#16a34a', hint: '所有身份的特征向量累计条数' },
  { label: '当前模式', value: MODE_TEXT[stats.value.mode] || '暂无特征',
    unit: '', color: '#7c3aed', hint: `特征维度：${stats.value.dim || 0}` },
  { label: '人脸库状态', value: stats.value.exists ? '已就绪' : '未创建',
    unit: '', color: stats.value.exists ? '#16a34a' : '#d97706', hint: '根目录是否已存在' }
])

/** 加载人脸库 */
async function reload () {
  busy.value = true
  try {
    const { data } = await getRoster()
    identities.value = (data && data.identities) || []
    stats.value = (data && data.stats) || {}
  } catch (e) {
    console.error('[facebank] 加载失败：' + e.message)
    ElMessage.error('加载人脸库失败：' + e.message)
  } finally {
    busy.value = false
  }
}

onMounted(reload)

/** 打开登记表单 */
function openEnroll () {
  form.value = { name: '', file: null }
  if (photoInput.value) photoInput.value.value = ''
  showEnroll.value = true
}

/** 提交登记 */
async function submitEnroll () {
  const name = (form.value.name || '').trim()
  const file = photoInput.value && photoInput.value.files && photoInput.value.files[0]
  if (!name) {
    ElMessage.warning('请填写姓名')
    return
  }
  if (!file) {
    ElMessage.warning('请选择人脸照片')
    return
  }
  busy.value = true
  try {
    const { data } = await enrollFace(name, file)
    ElMessage.success(`已登记「${name}」，当前 ${data && data.count ? data.count : ''} 条特征`)
    showEnroll.value = false
    await reload()
  } catch (e) {
    // 后端没装 face_recognition 时返回 501，这里把中文原因显示出来
    console.error('[facebank] 登记失败：' + e.message)
    ElMessage.error('登记失败：' + e.message)
  } finally {
    busy.value = false
  }
}

/** 删除身份 */
async function remove (name) {
  try {
    await ElMessageBox.confirm(
      `确定要删除「${name}」吗？该身份目录下的全部人脸特征都会被移除，且不可恢复。`,
      '删除人脸身份',
      { type: 'warning', confirmButtonText: '确认删除', cancelButtonText: '取消' }
    )
  } catch (e) {
    return                            // 用户点了取消
  }
  busy.value = true
  try {
    await deleteIdentity(name)
    ElMessage.success(`已删除「${name}」`)
    await reload()
  } catch (e) {
    console.error('[facebank] 删除失败：' + e.message)
    ElMessage.error('删除失败：' + e.message)
  } finally {
    busy.value = false
  }
}

/** 时间戳格式化 */
function formatTime (ts) {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  if (isNaN(d.getTime())) return '—'
  const p = n => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}
</script>
