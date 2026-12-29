以下是我用claude code 的plan模式 输入的“帮我列一份整合华为云IOT的方案，完成产品和设备的管理”



# 华为云IoT产品与设备管理集成计划

## 背景 (Context)

星海智伴养老护理平台需要在现有的设备管理CRUD基础上，集成华为云IoT平台的产品和设备管理能力。该功能之前已在 `master` 分支实现（通过华为云Java SDK直接调用IoTDA API），但在当前 `ai-iot-device` 分支被移除。现在需要以一种更规范的方式重新集成，使系统能够：

- 从华为云IoT平台同步产品列表并缓存到Redis
- 在华为云IoT平台上注册设备（同时本地保存）
- 查询设备在线状态、激活时间等IoT平台实时信息
- 查看设备物模型（影子数据）和产品服务能力

## 涉及模块

| 模块                    | 变更类型  | 说明                                         |
| ----------------------- | --------- | -------------------------------------------- |
| `xhzb-framework`        | 新增+修改 | 添加华为云SDK依赖、配置属性类、IoT客户端配置 |
| `xhzb-common`           | 修改      | 添加IoT相关Redis缓存键常量                   |
| `xhzb-nursing-platform` | 新增+修改 | 添加VO类、扩展Service/Controller             |
| `xhzb-admin`            | 修改      | 添加YAML配置                                 |

## 实施步骤

### 步骤1：添加华为云SDK依赖

**修改 `pom.xml` (根POM)**：
- 在 `<properties>` 中添加 `<huawei.sdk.version>3.1.105</huawei.sdk.version>`
- 在 `<dependencyManagement>` 中添加 `huaweicloud-sdk-core` 和 `huaweicloud-sdk-iotda`

**修改 `xhzb-framework/pom.xml`**：
- 添加依赖 `com.huaweicloud.sdk:huaweicloud-sdk-core`
- 添加依赖 `com.huaweicloud.sdk:huaweicloud-sdk-iotda`

### 步骤2：创建配置属性类

**新建 `xhzb-framework/.../config/properties/HuaWeiIotConfigProperties.java`**：
- `@ConfigurationProperties(prefix = "huaweicloud")`
- 属性：ak, sk, regionId, endpoint, projectId
- 参考现有 `AliOssConfigProperties.java` 的模式

### 步骤3：创建IoT客户端配置

**新建 `xhzb-framework/.../config/IotClientConfig.java`**：

- `@Configuration` 类，注入 `HuaWeiIotConfigProperties`
- `@Bean` 方法创建 `IoTDAClient` 实例
- 使用 `BasicCredentials` + AK/SK + `withDerivedPredicate`（标准版/企业版）
- 自定义 `Region(regionId, endpoint)`
- 参考现有 `OssAliyunAutoConfig.java` 的配置模式

### 步骤4：添加Redis缓存键

**修改 `xhzb-common/.../constant/CacheConstants.java`**：
- 添加 `IOT_ALL_PRODUCT_LIST = "iot:all_product_list"`（产品列表缓存）
- 添加 `IOT_DEVICE_LAST_DATA = "iot:device_last_data"`（设备最新数据）

### 步骤5：添加YAML配置

**修改 `xhzb-admin/src/main/resources/application-dev.yml`**：
```yaml
huaweicloud:
  ak: ${HUAWEI_AK:}
  sk: ${HUAWEI_SK:}
  regionId: cn-north-4
  endpoint: <实例接入地址>
  projectId: <项目ID>
```

敏感信息（ak/sk）使用环境变量占位符。

### 步骤6：创建VO类

**新建 `xhzb-nursing-platform/.../domain/vo/ProductVo.java`**：
- productId（产品ProductKey）、name（产品名称）

**新建 `xhzb-nursing-platform/.../domain/vo/DeviceDetailVo.java`**：
- 包含Device本地字段 + deviceStatus（在线状态）+ activeTime（激活时间）

### 步骤7：扩展Service接口

**修改 `IDeviceService.java`**，新增方法：
- `DeviceDetailVo selectDeviceByIotId(String iotId)` — 根据IoT设备ID查询（含华为云实时状态）
- `void syncProductList()` — 从华为云同步产品列表到Redis
- `List<ProductVo> allProduct()` — 从Redis获取产品列表
- `void register(Device device)` — 注册设备到华为云IoT平台
- `List<Map> queryServiceProperties(String iotId)` — 查询设备影子数据
- `List<ServiceCapability> queryProduct(String productKey)` — 查询产品服务能力

### 步骤8：实现Service逻辑

**修改 `DeviceServiceImpl.java`**，新增实现：
- 注入 `IoTDAClient` 和 `StringRedisTemplate`
- `selectDeviceByIotId` — 本地查询 + 华为云查询（状态、激活时间），时区转换
- `syncProductList` — 调用 `client.listProducts()`，JSON序列化存Redis
- `allProduct` — 从Redis读取并反序列化
- `register` — 唯一性校验（设备名、标识码、位置+产品），调用 `client.addDevice()`，本地保存
- `queryServiceProperties` — 调用 `client.showDeviceShadow()`，解析影子数据
- `queryProduct` — 调用 `client.showProduct()`，返回服务能力

### 步骤9：扩展Controller

**修改 `DeviceController.java`**，新增端点：

| 端点                                             | 方法 | 权限                   | 说明                      |
| ------------------------------------------------ | ---- | ---------------------- | ------------------------- |
| `/nursing/device/register`                       | POST | `nursing:device:add`   | 注册设备到华为云IoT       |
| `/nursing/device/allProduct`                     | GET  | 无需额外权限           | 获取产品列表（Redis缓存） |
| `/nursing/device/syncProductList`                | POST | `nursing:device:edit`  | 同步产品列表              |
| `/nursing/device/queryProduct/{productKey}`      | GET  | `nursing:device:query` | 查询产品服务能力          |
| `/nursing/device/queryServiceProperties/{iotId}` | GET  | `nursing:device:query` | 查询设备影子数据          |

修改已有 `GET /{id}` 端点，支持通过IoT设备ID查询（返回 `DeviceDetailVo`）。

### 步骤10：验证

1. `mvn clean compile` — 编译通过
2. 启动应用，确认 `IoTDAClient` Bean 创建成功
3. 通过Swagger UI (`http://localhost:8080/swagger-ui.html`) 测试：
   - POST `/syncProductList` 同步产品
   - GET `/allProduct` 查看产品列表
   - POST `/register` 注册新设备
   - GET `/{iotId}` 查看设备详情（含华为云状态）
   - GET `/queryProduct/{productKey}` 查看产品物模型
   - GET `/queryServiceProperties/{iotId}` 查看设备影子数据

## 关键设计决策

1. **保持现有 `selectDeviceById(Long id)` 不变**，新增 `selectDeviceByIotId(String iotId)` —— 避免破坏现有接口
2. **AK/SK 使用 `${HUAWEI_AK:}` 环境变量占位符** —— 安全性与灵活性
3. **版本号使用 `3.1.105` 最新稳定版**，统一在根POM属性中管理
4. **参照OSS模块（xhzb-oss）模式**组织配置类结构
5. **暂不引入AMQP消息接收**（属于设备数据上报功能，可后续迭代）

## 涉及文件清单

| 文件                                                         | 操作     | 模块             |
| ------------------------------------------------------------ | -------- | ---------------- |
| `pom.xml`                                                    | 修改     | 根               |
| `xhzb-framework/pom.xml`                                     | 修改     | framework        |
| `xhzb-framework/.../config/properties/HuaWeiIotConfigProperties.java` | **新建** | framework        |
| `xhzb-framework/.../config/IotClientConfig.java`             | **新建** | framework        |
| `xhzb-common/.../constant/CacheConstants.java`               | 修改     | common           |
| `xhzb-admin/src/main/resources/application-dev.yml`          | 修改     | admin            |
| `xhzb-nursing-platform/.../domain/vo/ProductVo.java`         | **新建** | nursing-platform |
| `xhzb-nursing-platform/.../domain/vo/DeviceDetailVo.java`    | **新建** | nursing-platform |
| `xhzb-nursing-platform/.../service/IDeviceService.java`      | 修改     | nursing-platform |
| `xhzb-nursing-platform/.../service/impl/DeviceServiceImpl.java` | 修改     | nursing-platform |
| `xhzb-nursing-platform/.../controller/DeviceController.java` | 修改     | nursing-platform |

## 风险与注意事项

- SDK版本与Java 17兼容性已验证（Huawei SDK 3.1.x支持Java 8+）
- 需确保开发环境能访问配置的华为云IoTDA实例端点
- `DateTimeZoneConverter` 工具类已存在于当前分支（无需新建）
- 时区处理：华为云返回UTC时间，需转换为北京时间（UTC+8）