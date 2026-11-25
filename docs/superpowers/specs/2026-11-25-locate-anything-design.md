# LocateAnything 单图文本定位接入设计

## 目的

在 X-AnyLabeling 的 AI 面板中选择 LocateAnything-3B，输入自然语言目标描述，对当前图片执行定位，并将返回结果作为矩形标注添加到画布和标签列表。

模型使用用户提供的本地权重 `D:\yoloModel\LocateAnything-3B\`，由用户通过独立环境 `D:\venvs\locateanything\Scripts\python.exe` 手动启动 **X-AnyLabeling-Server**。X-AnyLabeling 不加载模型权重，也不管理该服务的生命周期。

仓库已包含 `examples/vision_foundation/locateanything/README.md`，说明官方配套的 X-AnyLabeling-Server 已支持 LocateAnything。首版以复用该后端为前提，不再实现一套仓库内的平行推理服务。

## 范围

### 首版目标

- 在现有 AI 模型列表中选择 LocateAnything。
- 在 AI 面板输入文本提示，并显式点击运行。
- 支持通用多目标定位：使用模型的 multi-grounding 能力查找所有匹配目标。
- 将每个有效返回框转换为一个四顶点 `rectangle` Shape。
- 所有框默认使用用户输入的完整提示文本作为标签。
- 保留当前图片已有标注，追加新结果。
- 对无结果、连接失败、超时、服务错误和无效响应给出明确反馈。
- 推理沿用现有后台预测线程，不阻塞 UI。
- 更新现有 LocateAnything 示例文档，提供本机 X-AnyLabeling-Server 配置与启动说明。

### 非目标

- 不使用 R2/YOLO 进行初检，不实现检测结果复核或待确认标记。
- 不支持批量处理、视频、跟踪、点提示、框提示、OCR 专用模式或单目标模式。
- 不在主环境安装 LocateAnything 的 PyTorch/Transformers 依赖。
- 不自动下载权重，不自动启动或停止服务。
- 不将图片或提示发送到外部服务。
- 不改变现有模型、RemoteServer 其他模型或通用批量处理行为。

### 反目标

- 服务失败、返回空结果或响应无效时清空或覆盖已有标注。
- 将异常吞掉后让用户误以为定位成功。
- 在请求日志中输出完整 base64 图片。
- 为适配 LocateAnything 而复制一套通用远程模型客户端。

## 约束

- LocateAnything-3B 是 NVIDIA 的视觉语言定位模型，输入 RGB 图片和文本提示，输出文本形式的标签及 `<box>x1,y1,x2,y2</box>` 结构；模型解析器将 `[0,1000]` 归一化坐标转换为像素坐标。
- 模型采用 Transformers BF16 推理，依赖与主程序隔离。官方资料主要面向 Linux + NVIDIA GPU；本项目当前环境是 Windows，因此首次真实推理是验收的必要部分，不能仅凭单元测试宣称兼容。
- 服务默认仅绑定 `127.0.0.1`，不暴露到局域网或公网。
- 权重路径和专用 Python 路径是用户机器上的启动参数，不硬编码进应用业务逻辑。
- 模型许可证限制学术和非营利研究/R&D 使用；服务文档保留许可证提示，本设计不重新分发权重。

## 方案比较

### 1. 复用现有 RemoteServer 协议（已选择）

复用内置 Remote-Server 配置，沿用现有远程模型选择、图片编码、预测线程和 Shape 转换。手动启动的 X-AnyLabeling-Server 提供 `/v1/models` 和 `/v1/predict`，并在其现有 LocateAnything 适配器中调用模型。

优点：客户端和后端适配层均已有基础，改动最小。代价：LocateAnything 专用文本输入和追加行为需要接入现有通用控件/配置，不能假设 RemoteServer 默认行为已经满足。

### 2. 新建 LocateAnything 专用客户端与 HTTP 协议

在 X-AnyLabeling 中增加独立模型类，自定义请求和响应格式。

优点：协议可完全围绕 LocateAnything 定制。代价：重复远程请求、图片编码和 Shape 转换逻辑，维护成本高；首版没有足够理由承担。

### 3. 主进程直接加载 Transformers 模型

优点：无需 HTTP 服务。代价：与现有环境存在依赖和 CUDA 冲突风险，也不符合用户选择的手动独立服务方式，因此排除。

## 架构与组件

### 模型配置

复用内置 `anylabeling/configs/auto_labeling/remote_server.yaml`，不新增重复的 LocateAnything 模型入口。选择 **Remote-Server → LocateAnything → Grounding** 后，现有 RemoteServer 使用服务端公布的稳定 ID `locateanything` 和 `grounding`。

现有服务端任务元数据已声明 `edit_text`、`button_send` 和 `toggle_preserve_existing_annotations`。客户端固定 Grounding 任务、隐藏不必要的任务选择，并对 LocateAnything 强制追加结果；不得改变其他远程模型的任务和默认行为。

服务器地址沿用现有远程服务器设置，默认 `http://127.0.0.1:8000`。LocateAnything 与其他远程模型共用该地址和同一 X-AnyLabeling-Server 实例，不要求为 LocateAnything 单独设置 URL；首版不支持另一个仅运行 LocateAnything 的服务与现有远程服务同时在线。沿用 `remote_server.yaml` 的 180 秒超时。

### AI 面板交互

选择 LocateAnything 后：

- 显示文本提示输入框和运行按钮。
- 空提示或纯空白提示不能发起请求，显示“请输入目标描述”。
- 点击运行后使用现有预测状态防止同一客户端重复提交。
- 默认勾选/启用“保留已有标注”；首版不提供会清空已有标注的 LocateAnything 模式。隐藏该切换按钮，避免误切换为覆盖模式。
- 完成时状态栏显示新增框数量；无结果显示“未找到匹配目标”，而非错误。
- 请求期间切换图片时，沿用现有按图片路径处理结果的机制，不能把结果写到另一张图。

### 本地推理服务

复用 X-AnyLabeling-Server 的 LocateAnything 后端，在服务端 `configs/models.yaml` 启用 `locateanything`，并在 `configs/auto_labeling/locateanything.yaml` 将 `model_path` 设置为 `D:\yoloModel\LocateAnything-3B\`。用户从 X-AnyLabeling-Server 的受信源码目录，使用 `D:\venvs\locateanything\Scripts\python.exe` 手动启动服务。

- 地址：`127.0.0.1:8000`
- 启动命令：`D:\venvs\locateanything\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
- 依赖安装遵循现有 LocateAnything 示例，使用 Server 的 `[locateanything]` extra；不得通过 `[all]` 引入 Transformers 5.x 冲突。

服务启动时加载一次权重，后续请求复用同一模型实例。服务进程由用户启动、查看日志和终止。当前专用环境已确认存在 `torch` 和 `transformers`，但未确认 `fastapi`、`uvicorn` 或可导入的 Server `app`，因此环境准备属于实施步骤。

在接口联调前，先执行一次官方 `LocateAnythingWorker` 本地权重的最小推理（不经过 HTTP）。若这一步失败，先解决专用环境、CUDA 或官方依赖问题，再进入客户端集成；不得用模拟 worker 的结果替代真实验收。

### 复用的 HTTP 协议

#### 查询模型

`GET /v1/models`

返回 RemoteServer 可识别的 LocateAnything 模型元数据。客户端固定选择服务端现有的 Grounding 任务，不暴露 Detection、Pointing 或 Text Detection。任务元数据沿用服务端现有结构；实现时先记录实际响应并以其稳定 ID 联调，不另造一套模型/任务名称。

即使服务端元数据为 `batch_processing_mode: "text_prompt"`，首版客户端也对 LocateAnything 返回 `None` 作为批量模式，沿用现有“不支持批量”的提示；不得借现有批量模式绕过这个范围。

#### 单图预测

`POST /v1/predict`，Content-Type 为 JSON：

```json
{
  "model": "locateanything",
  "image": "data:image/jpeg;base64,...",
  "params": {
    "text_prompt": "people wearing red shirts",
    "current_task": "grounding"
  }
}
```

服务端现有 LocateAnything 适配器接受 `locateanything`、`grounding` 和非空 `text_prompt`。从 data URI 解码图片，校验图片可读取后转换为 RGB。不要信任客户端提供的文件路径，也不需要在服务端访问原始标注文件。

Server 的 Grounding 适配器调用 NVIDIA 官方 `LocateAnythingWorker.ground_multi(image, phrase, ...)`，其模板为：

`Locate all the instances that match the following description: [PHRASE].`

首版采用服务端现有的 `hybrid` 生成模式。沿用 Server 示例的 `max_image_size: 1024` 和 `max_new_tokens: 512` 作为保守起点；定位密集目标时，可在服务端 YAML 提高 token 上限。官方 worker 支持这些参数，不需要在客户端自定义生成参数。

服务端使用官方 `LocateAnythingWorker.parse_boxes(answer, image_width, image_height)`，它直接返回像素坐标字典列表。已核实的 Server 适配器直接将 `[0,1000]` 坐标除以 1000 后乘以**原始、未缩放图片**的宽高，并将反向端点交换为正向框；不是先解析到缩放图再二次映射。具体模型初始化沿用 Server 的 LocateAnything 适配器，不在 X-AnyLabeling 主环境导入该 worker。

成功响应：

```json
{
  "data": {
    "shapes": [
      {
        "label": "people wearing red shirts",
        "shape_type": "rectangle",
        "points": [[10.0, 20.0], [110.0, 20.0], [110.0, 120.0], [10.0, 120.0]],
        "score": null,
        "description": null,
        "difficult": false,
        "direction": 0,
        "attributes": {},
        "flags": null,
        "group_id": null,
        "kie_linking": []
      }
    ],
    "replace": false,
    "description": ""
  }
}
```

无有效目标时返回 `shapes: []` 和 `replace: false`，HTTP 状态仍为 200。

客户端协议错误返回 400；不支持模型/任务返回 400；图片无法解码返回 400；模型生成或内部错误返回 500，并带简短、安全的错误详情。详细堆栈仅记录到服务日志。HTTP 错误不得被转换成成功空结果。

### 输出解析与标注转换

- 服务端复用 LocateAnything 官方 `parse_boxes` 解析逻辑。
- 只接受四坐标 box；point、非法 token、非有限数值和残缺框不生成 Shape。
- 官方解析器按 `[0,1000]` 归一化坐标转换为像素坐标；现有 Server 适配器直接以原图宽高缩放，因此 `max_image_size` 只影响推理输入，不改变输出坐标系。
- 丢弃 `x2 <= x1` 或 `y2 <= y1` 的退化框。
- 忽略模型返回的语义标签，统一采用原始提示作为标签，避免一次请求产生不可预测的类别名。
- 多个有效框全部返回；首版不做 NMS、去重、置信度过滤或 R2 匹配。
- 响应 `replace: false`，服务端无权限删除客户端已有标注。
- 客户端对 LocateAnything 响应强制 `replace: false`，避免旧服务端未返回该字段时覆盖已有标注。
- 客户端只追加合法的矩形 Shape；任何失败都返回不替换的空结果，不创建部分不可信结果。
- 不自动保存标签文件；沿用 X-AnyLabeling 现有的修改状态和用户保存流程。

## 错误处理与可观察性

- 服务未启动、端口不可连接：提示检查 LocateAnything 服务和服务器地址，不修改标注。
- 请求超时：提示模型仍在加载/推理或服务无响应，不自动重复提交。
- HTTP 400/500：显示服务返回的简短错误，不修改标注。
- 返回 JSON 缺字段或 Shape 数据非法：视为协议错误并记录，不创建部分不可信结果。
- 模型文本不含有效框：作为无结果处理；若输出格式无法解析，应在服务日志记录原始输出以便诊断。
- 客户端日志只记录模型、提示和图片元数据，不记录图片 data URI。
- 服务日志记录加载、请求耗时、框数量和异常；不记录完整图片。

## 测试与验收

### 自动化测试

- 配置能加载并正确显示 LocateAnything 的文本输入与运行控件。
- 空提示不发送请求。
- 正常响应转换为全部矩形框，且保留已有标注。
- 空结果、超时、连接失败、HTTP 错误、无效 JSON 均不删除已有标注。
- data URI 图片解码、归一化坐标转换、边界钳制、退化框和残缺输出过滤。
- 未知模型/任务和空文本返回 400。
- 现有 RemoteServer 和其他模型回归测试通过。
- 服务测试使用假的 worker，不要求 CI 下载 3B 权重或拥有 NVIDIA GPU。

### 真实环境验收

1. 使用指定专用 Python 和本地权重启动服务，确认权重从本地加载且服务只监听回环地址。
2. 在 X-AnyLabeling 中选择 LocateAnything，输入英文目标短语并运行。
3. 对包含多个匹配目标的图片，所有有效返回框位置与目标一致，标签等于输入文本。
4. 预先保留一个人工标注，运行后它仍存在，新框被追加。
5. 对不含目标的图片，显示无结果且已有标注不变。
6. 停止服务后运行，界面给出明确连接错误且可继续标注。
7. 重启服务后可再次成功推理，无需修改主程序环境。

## 留给实现者的决定

- 采用 X-AnyLabeling-Server 现有 LocateAnything 适配器和依赖声明，不在本仓库实现另一套模型服务。
- 服务端模型/任务 ID 以实际 `/v1/models` 响应为准；若为 `locateanything` / `grounding` 之外的既有稳定值，使用既有值而非修改服务端协议。
- 在不改变其他远程模型行为的前提下，选择最小元数据扩展来显示文本输入并强制追加模式。
- 具体中英状态文案和翻译键按项目现有规范实现。
- Windows 若受官方依赖限制，记录实际阻碍；不得用未验证的替代模型冒充 LocateAnything 验收。
