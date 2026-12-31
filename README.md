# ComfyUI Nano Seamless Stitch (v2.0)

纳米级零色差局部重绘无痕贴回引擎，彻底消除局部重绘接缝、色差、发丝晕染与塑料补丁感。
Nano-precision zero-color-shift local inpaint stitcher suite for ComfyUI.

## ✨ 核心亮点 / Features
- **💎 全新旗舰节点 `NanoSeamlessStitch`（纳米级零色差无痕重绘贴回）**：
  1. **32-bit 浮点 OKLab 边界环带微对齐**：以 75% 权重紧贴遮罩外缘环带对齐色温与亮度，零 8-bit 量化断层，杜绝远景背景干扰接缝肤色。
  2. **边缘感知引导滤波（Guided Filter）遮罩吸附**：遮罩边缘自动贴合发丝、睫毛与动漫描线，彻底消除跨线渗色与绿/黑晕边。
  3. **高低频分离无痕融合**：低频层平滑消除色差接缝，高频层 100% 保留重绘区锐利描线与皮肤毛孔，并支持胶片微颗粒自动均衡。
  4. **三大专业预设模式**：`nano_adaptive_hybrid`（通用皮肤/全能）、`nano_multiband_crisp`（发丝/蕾丝）、`nano_solid_object_inpaint`（新增实心发辫/服饰/饰品防被背景染灰）。
  5. **遮罩外逐像素零改动硬锁**：未涂抹区 0.000 比特级无损。
- **旧节点原地增强（100% 兼容）**：`PoissonSeamlessStitch` 与 `MultiBandSeamlessStitch` 均已升级为 32-bit OKLab 边界环带锁色。

## 🧩 包含节点 / Nodes
| 节点类名 | 显示名称 | 说明 |
| :--- | :--- | :--- |
| `NanoSeamlessStitch` | 💎 纳米级零色差无痕重绘贴回 | v2.0 旗舰节点（支持 3 种模式 + 输出精细遮罩） |
| `MultiBandSeamlessStitch` | ★ 多频拉普拉斯无痕融合 v2 | 发丝/睫毛零晕染多频金字塔融合 |
| `PoissonSeamlessStitch` | ★ 泊松梯度域零色差无缝缝合 v2 | 经典梯度域泊松无缝克隆 |

## 📦 安装 / Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/AndreHallfes974/PoissonSeamlessStitch.git
```
重启 ComfyUI 即可使用。
