// 本地 Node 程序从用户配置文件读取密钥，向 XCrawl 发起单次请求。
// 程序把脱敏后的请求、响应正文与诊断信息写入指定目录，不自动重试。
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const cases = {
  '无认证搜索': { endpoint: '/v1/search', body: { query: 'openai', limit: 1 }, auth: false },
  '最小英文搜索': { endpoint: '/v1/search', body: { query: 'openai', limit: 1 } },
  '明确美国英文搜索': { endpoint: '/v1/search', body: { query: 'openai', location: 'US', language: 'en', limit: 1 } },
  '最小中文搜索': { endpoint: '/v1/search', body: { query: '国家统计局 2025年 国内生产总值', limit: 1 } },
  '原始中文参数复核': { endpoint: '/v1/search', body: { query: '国家统计局 2025年 国内生产总值', location: 'CN', language: 'zh', limit: 1 } },
  '原始英文参数复核': { endpoint: '/v1/search', body: { query: 'site:docs.xcrawl.com XCrawl API', location: 'US', language: 'en', limit: 1 } },
  '最小英文SERP': { endpoint: '/v1/serp', body: { engine: 'google_search', q: 'openai' } },
  'Bing引擎对照': { endpoint: '/v1/serp', body: { engine: 'bing_search', q: 'openai' } },
  'Bing中文对照': { endpoint: '/v1/serp', body: { engine: 'bing_search', q: '国家统计局 2025年 国内生产总值' } },
  '无地区中文SERP': { endpoint: '/v1/serp', body: { engine: 'google_search', q: '国家统计局 2025年 国内生产总值' } },
  '必填参数校验': { endpoint: '/v1/search', body: {} },
};

const [name, directory, transport = 'node'] = process.argv.slice(2);
if (!cases[name] || !directory || !['node', 'curl-direct', 'curl-env'].includes(transport)) {
  console.error('用法：node 排查XCrawl搜索失败.mjs <案例名> <结果目录> [node|curl-direct|curl-env]');
  console.error('案例：' + Object.keys(cases).join('、'));
  process.exit(2);
}
const file = path.join(directory, `${name}-${transport}.json`);
if (fs.existsSync(file)) throw new Error('已有同名原始结果，拒绝覆盖；请使用新的目录。');
const apiKey = JSON.parse(fs.readFileSync(path.join(os.homedir(), '.xcrawl/config.json'), 'utf8')).XCRAWL_API_KEY;
if (typeof apiKey !== 'string' || !apiKey.trim()) throw new Error('本地 XCrawl 密钥缺失');
const redact = value => String(value).replaceAll(apiKey, '[已隐藏密钥]');
const selected = cases[name];
const endpoint = `https://run.xcrawl.com${selected.endpoint}`;
const headers = { 'Content-Type': 'application/json' };
if (selected.auth !== false) headers.Authorization = `Bearer ${apiKey}`;
const allowedHeaders = new Set(['content-type', 'server', 'cf-ray', 'date', 'x-request-id', 'retry-after', 'location', 'cf-cache-status']);
const record = {
  evaluated_at: new Date().toISOString(), case: name, transport, endpoint,
  authentication: selected.auth === false ? 'omitted' : 'local_config_bearer', request: selected.body,
};
const started = Date.now();
try {
  let raw;
  if (transport === 'node') {
    const response = await fetch(endpoint, {
      method: 'POST', headers, body: JSON.stringify(selected.body),
      redirect: 'manual', signal: AbortSignal.timeout(45000),
    });
    record.http_status = response.status;
    record.response_headers = Object.fromEntries([...response.headers].filter(([key]) => allowedHeaders.has(key)));
    raw = await response.text();
  } else {
    // 密钥通过子进程标准输入交给 curl，不放进进程命令行或磁盘临时文件。
    const args = ['--config', '-', '--silent', '--show-error', '--include', '--connect-timeout', '10', '--max-time', '45', '--request', 'POST'];
    if (transport === 'curl-direct') args.push('--noproxy', '*');
    const quoted = value => JSON.stringify(String(value));
    const config = [`url = ${quoted(endpoint)}`, ...Object.entries(headers).map(([key,value])=>`header = ${quoted(`${key}: ${value}`)}`), `data = ${quoted(JSON.stringify(selected.body))}`].join('\n') + '\n';
    const result = await new Promise((resolve,reject)=>{
      const child=spawn('curl',args,{stdio:['pipe','pipe','pipe']});
      const stdout=[],stderr=[];
      child.stdout.on('data',chunk=>stdout.push(chunk)); child.stderr.on('data',chunk=>stderr.push(chunk));
      child.on('error',reject);
      child.on('close',code=>resolve({code,stdout:Buffer.concat(stdout).toString('utf8'),stderr:Buffer.concat(stderr).toString('utf8')}));
      child.stdin.end(config);
    });
    record.curl_exit_code=result.code;
    record.transport_error=redact(result.stderr);
    raw=result.stdout;
    // 代理可能先返回 CONNECT 200；逐个消费 HTTP 头块，再保存真正的响应正文。
    while (/^HTTP\/[\d.]+ \d{3}/.test(raw)) {
      const match=raw.match(/\r?\n\r?\n/); if(!match) break;
      const headerBlock=raw.slice(0,match.index);
      record.http_status=Number(headerBlock.match(/^HTTP\/[\d.]+ (\d{3})/)[1]);
      record.response_headers=Object.fromEntries(headerBlock.split(/\r?\n/).slice(1).map(line=>{
        const at=line.indexOf(':'); return [line.slice(0,at).toLowerCase(),line.slice(at+1).trim()];
      }).filter(([key])=>allowedHeaders.has(key)));
      raw=raw.slice(match.index+match[0].length);
    }
  }
  record.raw_body=redact(raw);
  try { record.response=JSON.parse(record.raw_body); record.response_format='json'; }
  catch { record.response_format='non_json'; }
  const body=record.response||{};
  record.business_status=body.status||body.search_metadata?.status||null;
  record.total_credits_used=body.total_credits_used??null;
  record.result_count=body.organic_results?.length??body.data?.data?.length??null;
} catch(error) {
  record.error_type=error.name;
  record.error_message=redact(error.message);
  record.cause_code=error.cause?.code||null;
}
record.elapsed_ms=Date.now()-started;
fs.mkdirSync(directory,{recursive:true});
fs.writeFileSync(file,JSON.stringify(record,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({file,http_status:record.http_status,status:record.business_status,credits:record.total_credits_used,result_count:record.result_count,format:record.response_format,error_type:record.error_type,message:record.response?.message,elapsed_ms:record.elapsed_ms}));
