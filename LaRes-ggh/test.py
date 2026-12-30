import httpx
from openai import OpenAI
http_client = httpx.Client(trust_env=False)
c = OpenAI(api_key='sk-ws-H.YYIIDXI.qQLR.MEYCIQDxLRGRPj2VYnuqVHhN1fwO265mOLEXu13yVmzmNtN0QgIhAOCu1xoeX-Z3mlcnYHMNuBgsrTfcInhhEWuL3s0wUTpi', 
           base_url='https://dashscope.aliyuncs.com/compatible-mode/v1', 
           http_client=http_client)

# 1. 列出可用模型
print('=== models ===')
try:
    print([m.id for m in c.models.list()])
except Exception as e:
    print('list failed:', e)

# 2. 单条测试
print('=== n=1 ===')
r = c.chat.completions.create(model='deepseek-v4.1-flash-1017',
    messages=[{'role':'user','content':'print OK'}], max_tokens=10)
print(repr(r.choices[0].message.content))

# 3. 多条测试（关键）
print('=== n=4 ===')
try:
    r = c.chat.completions.create(model='deepseek-v4.1-flash-1017',
        messages=[{'role':'user','content':'print OK'}], n=4, max_tokens=10)
    print('requested 4, got', len(r.choices))
except Exception as e:
    print('n>1 FAILED:', e)