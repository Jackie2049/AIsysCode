
Tool-use是指大模型能够调用和使用外部工具来扩展自身能力的机制

Function-call是大模型tool-use的一种具体实现方式和技术规范。它是OpenAI等公司提出的标准协议，让大模型能够以结构化的方式调用外部函数。

function-call是大模型tool-use的一种主流实现方式。
function-call是实现：是tool-use的具体技术实现和标准化协议

function-call的优势在于其标准化和结构化，使得工具调用更加可靠和可控。大模型通过这种方式，能够在保持推理能力的同时，获得访问外部世界的能力。

function-call标准协议框架
用户查询 → LLM推理 → 决定调用函数 → 输出JSON格式调用信息 → 系统执行函数 → 返回结果 → LLM继续生成回答
- STEP 1 - 函数定义（Function Schema）：框架或者用户定义可供Agent使用的工具函数；
- STEP 2 - 请求推理：用户问题和工具选项组成prompt输入模型进行推理；
- STEP 3 - 模型判断：Agent判断是否需要调用函数并输出答复1；
- STEP 4 - 函数执行：框架按答复1组装请求，进行函数调用；
- STEP 5 - 最终回答：框架发送函数调用结果给Agent并得到最终答复2；

tool-use的本质
确实，tool-use代表了大模型从纯文本生成器向智能代理（Agent）的进化：
传统LLM：输入token → 输出token，只能基于训练知识回答
tool-use LLM：输入token → 决策是否调用工具 → 执行工具 → 基于结果继续推理

除了function-call，还有其他形式的tool-use：
ReAct模式：让LLM生成"思考过程 + 行动指令"的文本，然后解析执行
Tool Prompting：通过精心设计的提示词让LLM理解如何使用工具
API调用：直接在LLM输出中嵌入API调用指令

Function-Call协议
1. 函数定义规范（Function Schema）
每个工具函数都需要用JSON Schema格式定义：
{
  "name": "function_name",           // 函数名，必须唯一
  "description": "函数描述",         // 告诉LLM这个函数是做什么的
  "parameters": {                    // 参数定义
    "type": "object",
    "properties": {                  // 参数列表
      "param1": {
        "type": "string",            // 参数类型
        "description": "参数描述"    // 参数说明
      },
      "param2": {
        "type": "integer",
        "enum": [1, 2, 3],          // 可选值枚举
        "description": "参数描述"
      }
    },
    "required": ["param1"]           // 必需参数列表
  }
}
2. API请求格式
在chat completions API中添加functions参数：
{
  "model": "gpt-3.5-turbo",
  "messages": [...],
  "functions": [                    // 可用的函数列表
    {
      "name": "get_weather",
      "description": "获取天气信息",
      "parameters": {...}
    },
    {
      "name": "search_web",
      "description": "搜索网络信息", 
      "parameters": {...}
    }
  ],
  "function_call": "auto"           // 调用模式："auto", "none", 或指定函数名
}
3. 模型响应格式
当模型决定调用函数时，返回格式：
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,              // 内容为空，因为要调用函数
      "function_call": {            // 函数调用信息
        "name": "get_weather",      // 要调用的函数名
        "arguments": "{\"city\": \"北京\", \"unit\": \"celsius\"}"  // 参数JSON字符串
      }
    }
  }]
}
4. 函数执行结果反馈
执行函数后，将结果作为特殊消息类型返回：
{
  "role": "function",               // 消息角色为"function"
  "name": "get_weather",            // 函数名
  "content": "{\"temperature\": 25, \"condition\": \"晴朗\"}"  // 执行结果
}
5. 完整对话流程
一个完整的function-call对话流程：
// 第1步：用户查询 + 函数定义
{
  "messages": [
    {"role": "user", "content": "北京天气如何？"}
  ],
  "functions": [天气函数定义],
  "function_call": "auto"
}

// 第2步：模型响应函数调用
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "function_call": {
        "name": "get_weather",
        "arguments": "{\"city\": \"北京\"}"
      }
    }
  }]
}

// 第3步：添加函数结果，继续对话
{
  "messages": [
    {"role": "user", "content": "北京天气如何？"},
    {"role": "assistant", "content": null, "function_call": {...}},
    {"role": "function", "name": "get_weather", "content": "天气数据"}
  ]
}

// 第4步：模型基于结果生成最终回答
{
  "choices": [{
    "message": {
      "role": "assistant", 
      "content": "北京今天天气晴朗，温度25度。"
    }
  }]
}

除了tool-use（工具使用能力），大模型成为智能Agent还需要以下几个核心"能力"：
- planning
- memory & context
- reasoning
- learning & adaptation
- decision
- self-reflection
在解决复杂问题时：
规划：制定解决方案步骤
推理：分析问题本质
记忆：回顾相关历史经验
tool-use：调用外部工具获取信息
反思：评估解决方案质量
学习：积累经验用于未来
这样的大模型Agent才能真正成为可靠的智能助手！
感知输入 → 记忆检索 → 推理分析 → 规划决策 → 执行行动 → 反思学习 → 适应调整

Tool-Use（概念）
├── Function-Call（当前主流实现）
│   ├── OpenAI Functions
│   ├── Google Function Calling  
│   └── Claude Tools
└── MCP（新兴标准化协议）
    ├── 更好的安全模型
    ├── 跨平台兼容性
    └── 开放生态

Function-Call代码示例（参考OpenAI文档）
```python
from openai import OpenAI
import json

client = OpenAI()

# 1. Define a list of callable tools for the model
tools = [
    {
        "type": "function",
        "name": "get_horoscope",
        "description": "Get today's horoscope for an astrological sign.",
        "parameters": {
            "type": "object",
            "properties": {
                "sign": {
                    "type": "string",
                    "description": "An astrological sign like Taurus or Aquarius",
                },
            },
            "required": ["sign"],
        },
    },
]

def get_horoscope(sign):
    return f"{sign}: Next Tuesday you will befriend a baby otter."

# Create a running input list we will add to over time
input_list = [
    {"role": "user", "content": "What is my horoscope? I am an Aquarius."}
]

# 2. Prompt the model with tools defined
response = client.responses.create(
    model="gpt-5",
    tools=tools,
    input=input_list,
)

# Save function call outputs for subsequent requests
input_list += response.output

for item in response.output:
    if item.type == "function_call":
        if item.name == "get_horoscope":
            # 3. Execute the function logic for get_horoscope
            horoscope = get_horoscope(json.loads(item.arguments))
            
            # 4. Provide function call results to the model
            input_list.append({
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": json.dumps({
                  "horoscope": horoscope
                })
            })

print("Final input:")
print(input_list)

response = client.responses.create(
    model="gpt-5",
    instructions="Respond only with a horoscope generated by a tool.",
    tools=tools,
    input=input_list,
)

# 5. The model should be able to give a response!
print("Final output:")
print(response.model_dump_json(indent=2))
print("\n" + response.output_text)
```