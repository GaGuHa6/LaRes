import httpx
from openai import OpenAI
http_client = httpx.Client(trust_env=False)
c = OpenAI(api_key='sk-ws-H.YYIIDXI.qQLR.MEYCIQDxLRGRPj2VYnuqVHhN1fwO265mOLEXu13yVmzmNtN0QgIhAOCu1xoeX-Z3mlcnYHMNuBgsrTfcInhhEWuL3s0wUTpi', 
           base_url='https://dashscope.aliyuncs.com/compatible-mode/v1', 
           http_client=http_client)

r = c.chat.completions.create(
    model='deepseek-v4.1-flash-1017',
    messages=[{'role':'user','content':'写一个 python 函数 add(a,b) 返回 a+b'}],
    max_tokens=800, temperature=1.0)
print('len:', len(r.choices[0].message.content or ''))
print('content:', repr((r.choices[0].message.content or '')[:400]))
print('finish_reason:', r.choices[0].finish_reason)
print('usage:', r.usage)