# -*- coding: utf-8 -*-
"""AI 어시스턴트 노드: 웹 대화창(기본 포트 8080)의 문장을 Ollama 의 LLM 이 해석해 토픽으로 보냄. 모터는 쓰지 않음
   발행: /run (출발), /emergency_stop (긴급 정지), /set_speed (속도).  /llm_command 토픽으로도 명령 가능"""
import http.server
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

NAMES = {'start': '출발', 'stop': '정지', 'status': '상태 확인', 'slower': '속도 줄이기', 'faster': '속도 올리기',
         'go': '목적지로 출발', 'goal': '목적지 정하기', 'none': '일반 대화'}
PLACES = {'school': '학교', 'home': '집'}
RULE = """너는 자율주행 자동차의 어시스턴트다. 사용자의 문장을 읽고 JSON 하나만 답한다.
형식: {"action": "...", "place": "school 또는 home 또는 빈칸", "reply": "짧은 한국어 한 문장"}
장소는 학교(school)와 집(home) 두 곳뿐이다.
action 은 다음 중 하나다.
go = 학교나 집으로 지금 가라는 뜻
goal = 출발은 하지 않고 목적지만 정하거나 바꾸라는 뜻
start = 장소 없이 지금 출발하거나 다시 달리라는 뜻
stop = 멈추라는 뜻, 위험하다는 뜻, 출발하지 말라는 뜻
status = 차의 상태, 속도, 위치를 묻는 뜻
slower = 속도를 줄이라는 뜻
faster = 속도를 올리라는 뜻
none = 위에 해당하지 않음, 애매함"""
SAMPLES = [('출발해', 'start', '', '출발합니다.'), ('학교로 가자', 'go', 'school', '학교로 갑니다.'),
           ('집에 데려다줘', 'go', 'home', '집으로 갑니다.'), ('목적지를 학교로 바꿔줘', 'goal', 'school', '목적지를 바꿉니다.'),
           ('목적지 변경', 'goal', '', '어디로 갈까요?'), ('앞에 사람 있어!', 'stop', '', '멈춥니다.'),
           ('아직 출발하지 마', 'stop', '', '출발하지 않습니다.'), ('지금 뭐 하고 있어?', 'status', '', '상태를 확인합니다.'),
           ('좀 천천히 가', 'slower', '', '속도를 줄입니다.'), ('더 빨리 가줘', 'faster', '', '속도를 올립니다.'),
           ('안녕', 'none', '', '안녕하세요! 학교나 집으로 모실게요.')]
# 이 말이 들어 있으면 LLM 을 기다리지 않고 먼저 멈춤
DANGER = re.compile(r'멈|정지|스톱|스탑|세워|서라|그만|위험|안\s*돼|브레이크|하지\s*마|가지\s*마|stop|halt|brake', re.I)
PLACE_WORDS = {'school': r'학교|스쿨|school', 'home': r'집|홈(?!페이지)|\bhome\b'}
# 한국어를 잘 하는 모델부터
GOOD_MODELS = ('qwen2.5', 'qwen3', 'gemma3', 'exaone', 'llama3.2', 'gemma2', 'qwen', 'llama')


def find_place(text):
    """문장에 나온 장소. '학교 말고 집' 이면 집"""
    text = re.sub(r'^.*(말고|아니고|아니라|대신)', '', text) if re.search(r'(말고|아니고|아니라|대신)\s*\S', text) else text
    said = [n for n, w in PLACE_WORDS.items() if re.search(w, text, re.I)]
    return said[0] if len(said) == 1 else ''


def quick(text):
    """누가 봐도 분명한 명령은 LLM 을 기다리지 않고 바로 알아들음. 반환: (동작, 장소) 또는 None"""
    t = re.sub(r'[.!~,ㅋㅎ^]+', ' ', text).strip().lower()
    place = find_place(t)
    if re.search(r'목적지', t) and re.search(r'바꿔|바꾸|변경|설정|정해|지정|선택|로$', t):
        return 'goal', place
    if re.search(r'상태|지금 (뭐|어디)|속도.*(알려|얼마|몇)|어디(야|쯤|에 있)', t):
        return 'status', ''
    if re.search(r'[?？]|언제|왜|얼마|까지|어떻게|어때|어떤|누구|몇', t) or len(t) > 30:
        return None                                         # 질문이나 긴 말은 LLM 에게
    both = all(re.search(w, t, re.I) for w in PLACE_WORDS.values())
    if both and not place:
        return None
    if place and re.search(r'바꿔|바꾸|변경|설정', t):
        return 'goal', place
    if place and (re.search(r'가자|가줘|가 줘|가라|가세요|갑시다|갈래|가고 ?싶|가 ?주세요|가$|갈게|데려다|태워|이동|출발|안내|모셔|go', t)
                  or re.fullmatch(r'(학교|집|스쿨|홈|school|home)(로|으로|에)?( 요)?', t)):
        return 'go', place
    if not place and re.fullmatch(r'((자|이제|그럼|지금|바로|빨리|얼른|다시|좀|차|그만 쉬고)\s*)*(출발|시작|주행|가자|갑시다|가라|가줘|가 줘|달려|달리자|고고|go|start)'
                                  r'(\s*(해|하자|하라|하세요|합시다|해라|해줘|해 줘|해주세요|시작|시작해|줘|요|고))*', t):
        return 'start', ''
    if re.search(r'속도.*(줄|낮|늦)|천천히|느리게|살살', t):
        return 'slower', ''
    if re.search(r'속도.*(올|높|늘)|더 빨리|빠르게|빨리 (가|달)', t):
        return 'faster', ''
    return None


STATES = {'WAIT': '출발 대기', 'STOP': '정지', 'DONE': '도착 완료', 'RUN LANE': '차선 주행 중', 'RUN SEARCH': '차선을 찾는 중',
          'RUN TEE': 'T자로 진입 중',
          'RUN RIGHT': '오른쪽으로 회전 중', 'RUN LEFT': '왼쪽으로 회전 중', 'RUN STOP': '정지 표지판으로 가는 중'}
HELLO = '안녕하세요! 자율주행 어시스턴트입니다. 어디로 갈까요? 지도에서 학교나 집을 누르거나, "학교로 가자", "멈춰", "현재 상태 알려줘" 등을 입력해 주세요.'

PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI 어시스턴트 대화</title>
<style>
*{box-sizing:border-box;margin:0}
body{height:100vh;height:100dvh;background:#141a33;color:#e8ecfa;font:15px/1.55 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;display:flex;justify-content:center}
main{width:100%;max-width:1360px;height:100%;padding:14px;display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) auto;gap:12px}
#map{grid-row:1/3;display:flex;flex-direction:column;overflow:hidden}
#map svg.course{flex:1;min-height:0;width:100%;background:#eef0fa;display:block}
#map header button{margin-left:auto;padding:6px 14px;border-radius:9px;border:1px solid #56639a;background:#222b4f;font-size:13px}
.spot{cursor:pointer}.spot rect.card{fill:#fff;stroke:#b8bdd6;stroke-width:.6}.spot.on rect.card{stroke:#1257e6;stroke-width:1.8}
.spot:hover rect.card{fill:#e6eeff}.spot:focus-visible{outline:none}.spot:focus-visible rect.card{stroke:#d63d58;stroke-width:1.8}
.spot text{font-size:5.4px;font-weight:700;text-anchor:middle;fill:#25304f}
@media(max-width:900px){body{height:auto}main{height:auto;grid-template-columns:minmax(0,1fr);grid-template-rows:auto}#map{grid-row:auto}#map svg.course{flex:none;aspect-ratio:1.25}#chat{height:62vh}#control{position:sticky;bottom:0}}
section{background:#222b4f;border:1px solid #343f6b;border-radius:14px}
#chat{flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:12px;padding:13px 16px;background:#2a3358;border-bottom:1px solid #343f6b}
header svg{flex:none}
h1{font-size:16px}header p{font-size:12.5px;color:#a9b4db}
#badge{margin-left:auto;font-size:12.5px;padding:3px 11px;border-radius:7px;white-space:nowrap;background:#1d4a45;color:#7ff0c4}
#badge.off{background:#5a2b3a;color:#ffb3bf}
#log{flex:1;min-height:0;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}
.m{max-width:84%;align-self:flex-start}.m.me{align-self:flex-end}
.b{background:#36406b;border-radius:12px;padding:10px 14px;overflow-wrap:anywhere}
.me .b{background:#2563eb;color:#fff}
.stop .b{background:#8c2f45}.start .b{background:#1f5f58}.warn .b{background:#66522a}
.t{font-size:12px;color:#97a3cf;margin:4px 4px 0}.me .t{text-align:right}
#quick{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:11px 16px;background:#2a3358;border-top:1px solid #343f6b;font-size:13px;color:#b9c3e6}
button{font:inherit;color:inherit;cursor:pointer;border:0}
button:focus-visible,input:focus-visible{outline:3px solid #9dc0ff;outline-offset:2px}
#quick button{padding:6px 14px;border-radius:99px;border:1px solid #56639a;color:#e8ecfa;background:#222b4f}
#quick .go{background:#28519f;border-color:#4b80dd}#quick .no{background:#7c3145;border-color:#c0566f}
form{display:flex;gap:9px;padding:0 16px 14px;background:#2a3358}
input{flex:1;min-width:0;font:inherit;color:#fff;background:#161d3a;border:1px solid #4a578c;border-radius:10px;padding:11px 14px}
input::placeholder{color:#8f9bc8}
form button{background:#2563eb;color:#fff;font-weight:700;border-radius:10px;padding:0 20px}
#control{padding:13px 16px 16px}
#line{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;color:#b9c3e6;margin-bottom:11px}#line b{color:#fff}
#line :first-child{margin-right:auto;font-weight:700;color:#e8ecfa}
.big{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.big button{border-radius:13px;padding:15px 8px;color:#fff;border:2px solid transparent}
.big strong{display:block;font-size:18px}.big span{font-size:12.5px;opacity:.92}
#go{background:#1257e6}#no{background:#d63d58;border-color:#ff9fb0}
.big button:active{transform:translateY(2px)}
</style></head><body><main>
<section id="map"><header><div><h1>실시간 지도</h1><p id="hint">학교나 집을 누르면 그곳으로 출발합니다</p></div><button id="home0" type="button">차를 출발점으로</button></header>
<svg class="course" id="svg" role="group" aria-label="주행 지도"></svg></section>
<section id="chat"><header>
<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><circle cx="17" cy="17" r="17" fill="#3a4a86"/><path d="M9 11h16v10H16l-4 4v-4H9z" fill="none" stroke="#a9c8ff" stroke-width="2" stroke-linejoin="round"/><path d="M13 16h.01M17 16h.01M21 16h.01" stroke="#a9c8ff" stroke-width="2.6" stroke-linecap="round"/></svg>
<div><h1>AI 어시스턴트 대화</h1><p>자연어 명령으로 차량을 제어하거나 상태를 확인하세요</p></div><div id="badge" class="off">연결 중</div></header>
<div id="log" aria-live="polite"></div>
<div id="quick">빠른 명령:<button type="button">현재 상태 알려줘</button><button type="button" class="go">출발해</button><button type="button" class="no">긴급 정지</button><button type="button">학교로 가자</button><button type="button">집으로 가자</button><button type="button">속도 줄여줘</button><button type="button">목적지 변경</button></div>
<form><input id="text" maxlength="200" autocomplete="off" aria-label="명령 입력" placeholder="명령어 또는 질문을 입력하세요 (예: 출발해, 멈춰, 속도 알려줘)..."><button>전송</button></form></section>
<section id="control"><div id="line"><span>주행 명령 제어</span><span>상태 <b id="state">-</b></span><span>속도 <b id="speed">0</b> cm/s</span><span>목적지 <b id="goal">없음</b></span><span>LLM <b id="brain">-</b></span></div>
<div class="big"><button id="go" type="button"><strong>▷ 출발 (START)</strong><span>자율주행 시작</span></button>
<button id="no" type="button"><strong>⊘ 긴급 정지 (E-STOP)</strong><span>즉시 속도 0 / 제동 · 단축키 Esc</span></button></div></section>
</main><script>
const $=i=>document.getElementById(i),log=$('log');let last=0,lost=0;
function add(m){const d=document.createElement('div');d.className='m '+m.who+' '+m.kind;
 const b=document.createElement('div');b.className='b';b.textContent=m.text;
 const t=document.createElement('div');t.className='t';t.textContent=(m.who==='me'?'나':'어시스턴트')+' · '+m.time+(m.note?' · '+m.note:'');
 d.append(b,t);log.append(d);log.scrollTop=log.scrollHeight}
async function post(p,o){const c=new AbortController(),k=setTimeout(()=>c.abort(),1500);
 try{const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o),signal:c.signal});if(!r.ok)throw 0;return true}
 catch(e){return false}finally{clearTimeout(k)}}
const fail=t=>add({who:'car',kind:'stop',text:t,time:new Date().toLocaleTimeString('ko-KR'),note:''});
async function estop(){for(let i=0;i<3;i++)if(await post('/button',{name:'stop'}))return;
 fail('차와 연결이 끊겨 정지 명령을 보내지 못했습니다! 차를 직접 잡거나 전원을 끄세요.')}
async function send(t){if(!await post('/command',{text:t}))fail('차와 연결이 끊겨 명령을 보내지 못했습니다: '+t)}
$('no').onclick=estop;$('go').onclick=async()=>{if(!await post('/button',{name:'start'}))fail('차와 연결이 끊겨 출발 명령을 보내지 못했습니다.')};
document.querySelectorAll('#quick button').forEach(b=>b.onclick=()=>b.className==='no'?estop():send(b.textContent));
document.querySelector('form').onsubmit=e=>{e.preventDefault();const t=$('text').value.trim();if(t){$('text').value='';send(t)}};
addEventListener('keydown',e=>{if(e.key==='Escape'&&!e.repeat)estop()});
const NS='http://www.w3.org/2000/svg',PLACE={school:'학교',home:'집'};let key='',S=null,trail=[];
const ART={school:'<path d="M-9 4V-3H9V4Z" fill="#a9c4e8"/><path d="M-4 4V-5H4V4Z" fill="#c9dcf5"/><path d="M-5-5 0-9 5-5Z" fill="#d1495b"/><path d="M0-9V-13" stroke="#555" stroke-width=".6"/><path d="M0-13H4V-10.6H0Z" fill="#e63950"/><circle cy="-3" r="1.3" fill="#fff" stroke="#456" stroke-width=".4"/><path d="M-1.6 4V0H1.6V4ZM-7.6 1V-1.6H-5.4V1ZM5.4 1V-1.6H7.6V1Z" fill="#456fa8"/>',
home:'<path d="M4-4V-10H6.4V-2Z" fill="#b35c74"/><path d="M-7 4V-4H7V4Z" fill="#fbe6c9"/><path d="M-9.4-3 0-10.5 9.4-3Z" fill="#b065b8"/><path d="M-1.8 4V-1.5H1.8V4Z" fill="#8a5a7a"/><path d="M3-1.8H5.6V.8H3ZM-5.6-1.8H-3V.8H-5.6Z" fill="#7fb8e6"/>'};
const pts=q=>q.map(p=>p[0].toFixed(1)+','+(-p[1]).toFixed(1)).join(' ');
function build(s){S=s;const[x0,y0,x1,y1]=s.box,v=$('svg');v.setAttribute('viewBox',[x0,-y1,x1-x0,y1-y0].join(' '));
 const a=pts(s.main),b=pts([s.ends.left,s.ends.right]),w=s.road,L=(p,c,n,e='')=>`<polyline points="${p}" fill="none" stroke="${c}" stroke-width="${n}" stroke-linejoin="round" ${e}/>`;
 const T=s.main[s.main.length-1],h=w/2,c=w*.16,cor=(t,k,o)=>{const x=T[0]-h-k,y=-T[1]+t*(h+k);return `<path d="M${x+o} ${y-t*o}L${x+o} ${y+t*c}Q${x} ${y} ${x-c} ${y}L${x-c} ${y-t*o}Z"/>`};
 const fill=(k,col)=>L(a,col,w+2*k)+L(b,col,w+2*k)+`<g fill="${col}">${cor(1,k,.8)}${cor(-1,k,.8)}</g>`;
 v.innerHTML=fill(1,'#25283c')+fill(.45,'#d6c33c')+fill(-.2,'#25283c')+L(a,'#d6c33c',1)+L(b,'#d6c33c',1)+
 '<polyline id="way" fill="none" stroke="#4aa3ff" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/><polyline id="done" fill="none" stroke="#5fe08a" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/>'+
 Object.entries(s.spots).map(([n,p])=>`<g class="spot" id="spot-${n}" tabindex="0" role="button" aria-label="${PLACE[n]}(으)로 가기" transform="translate(${p[0]} ${-p[1]})"><rect class="card" x="-13" y="-14.5" width="26" height="28" rx="2.5"/>${ART[n]}<text y="10.6">${PLACE[n]}</text></g>`).join('')+
 '<path id="car" d="M0-8 5.5 5H-5.5Z" fill="#eb4682" stroke="#fff" stroke-width=".8" stroke-linejoin="round"/>';
 for(const n in s.spots){const g=$('spot-'+n),f=()=>go(n);g.onclick=f;g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();f()}}}}
async function go(n){if(!await post('/button',{name:n}))fail('차와 연결이 끊겨 목적지를 보내지 못했습니다.')}
$('home0').onclick=async()=>{trail=[];await post('/button',{name:'reset'})};
function paint(d){if(!d.shape)return;const k=JSON.stringify(d.shape);if(k!==key){key=k;build(d.shape)}
 $('goal').textContent=PLACE[d.goal]||'없음';for(const n in S.spots)$('spot-'+n).classList.toggle('on',d.goal===n);
 const e=d.goal&&S.ends[d.goal==='school'?'left':'right'];$('way').setAttribute('points',e?pts([...S.main,e]):'');
 if(!d.pose)return;const[x,y,a]=d.pose,q=trail[trail.length-1];
 if(q){const m=Math.hypot(q[0]-x,q[1]-y);if(m>18)trail=[];if(m>.7)trail.push([x,y])}else trail.push([x,y]);
 $('done').setAttribute('points',pts(trail));$('car').setAttribute('transform',`translate(${x} ${-y}) rotate(${a})`)}
async function poll(){try{const c=new AbortController(),k=setTimeout(()=>c.abort(),2000);
 const r=await fetch('/news?after='+last,{signal:c.signal}),d=await r.json();clearTimeout(k);
 if(d.last<last){last=0;log.textContent=''}else{d.talk.forEach(add);last=d.last}
 lost=0;$('badge').textContent=d.online?'온라인':'주행 꺼짐';$('badge').className=d.online?'':'off';
 $('state').textContent=d.state;$('speed').textContent=d.speed;$('brain').textContent=d.brain;paint(d)}
 catch(e){if(++lost>2){$('badge').textContent='연결 끊김';$('badge').className='off';$('state').textContent='알 수 없음'}}
 setTimeout(poll,300)}
poll();$('text').focus();
</script></body></html>
"""


class Ollama(object):
    def __init__(self, url, model):
        self.url, self.model = url.rstrip('/'), model
        self.form = {'type': 'object', 'required': ['action', 'place', 'reply'], 'properties': {
            'action': {'type': 'string', 'enum': list(NAMES)}, 'place': {'type': 'string', 'enum': ['school', 'home', '']},
            'reply': {'type': 'string'}}}                  # LLM 이 이 형식으로만 답하게 함
        self.web = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, path, body=None, wait=60):
        data = None if body is None else json.dumps(body).encode('utf-8')
        req = urllib.request.Request(self.url + path, data, {'Content-Type': 'application/json'})
        with self.web.open(req, timeout=wait) as f:
            return json.loads(f.read().decode('utf-8'))

    def choose(self):
        """모델을 안 정했으면 설치된 것 중 가장 작은 대화 모델"""
        found = [(m.get('size', 0), m['name']) for m in self.call('/api/tags', wait=5).get('models', [])]
        found = sorted(m for m in found if 'embed' not in m[1] and 'cloud' not in m[1] and m[0] > 1e8)
        if self.model:
            return any(n == self.model or n == self.model + ':latest' for _, n in found), found
        if found:                                           # 작은 순서로 정렬돼 있음. 2.8GB 가 넘으면 메모리가 부족할 수 있음
            def rank(m):
                kind = next((i for i, g in enumerate(GOOD_MODELS) if m[1].startswith(g)), 99)
                return (kind == 99 or m[0] < 3e8, m[0] > 2.8e9, m[0] < 9e8, kind, m[0])
            self.model = min(found, key=rank)[1]
        return bool(found), found

    def ask(self, text):
        chat = [{'role': 'system', 'content': RULE}]
        for q, a, c, b in SAMPLES:
            chat += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': json.dumps({'action': a, 'place': c, 'reply': b}, ensure_ascii=False)}]
        body = {'model': self.model, 'messages': chat + [{'role': 'user', 'content': text}], 'stream': False,
                'format': self.form, 'think': False, 'keep_alive': '30m',
                'options': {'temperature': 0, 'num_ctx': 1024, 'num_predict': 90}}
        try:
            got = self.call('/api/chat', body)
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            body.pop('think')                               # think 를 모르는 모델
            try:
                got = self.call('/api/chat', body)
            except urllib.error.HTTPError:
                body['format'] = 'json'                     # 형식 지정을 모르는 예전 Ollama
                got = self.call('/api/chat', body)
        answer = json.loads(got['message']['content'])
        answer = answer if isinstance(answer, dict) else {}
        action = answer.get('action')
        place = find_place(text) or str(answer.get('place') or '')      # 문장에 직접 나온 장소를 먼저 믿음
        return action if action in NAMES else 'none', place if place in PLACES else '', str(answer.get('reply') or '')[:200]


class Commander(Node):
    def __init__(self):
        super().__init__('llm_node')
        self.llm = Ollama(self.declare_parameter('url', 'http://127.0.0.1:11434').value,
                          self.declare_parameter('model', '').value)
        self.port = self.declare_parameter('port', 8080).value
        self.pub_run = self.create_publisher(Bool, '/run', 1)
        self.pub_stop = self.create_publisher(Bool, '/emergency_stop', 5)
        self.pub_speed = self.create_publisher(String, '/set_speed', 1)
        self.pub_goal = self.create_publisher(String, '/goal', 1)
        self.pub_go = self.create_publisher(String, '/go_to', 1)
        self.pub_reset = self.create_publisher(Bool, '/map_reset', 1)
        self.state, self.heard, self.count = '', 0.0, 0
        self.goal, self.passed, self.shape, self.pose = '', False, None, None
        self.create_subscription(String, '/goal_state', self.on_goal, 1)
        self.create_subscription(String, '/map_shape', self.on_shape, 1)
        self.create_subscription(String, '/map_pose', self.on_map_pose, 1)
        self.setting, self.track, self.dist = 0.0, [], 0.0
        self.talk, self.lock, self.brain = [], threading.Lock(), '준비 중'
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.create_subscription(String, '/speed_setting', self.on_setting, 1)
        self.create_subscription(String, '/car_pose', self.on_pose, 5)
        self.create_subscription(String, '/llm_command', lambda m: self.command(m.data), 5)
        self.say(HELLO)

    def on_state(self, msg):
        before, self.state, self.heard = self.state, msg.data, time.time()
        if self.state == 'DONE' and before.startswith('RUN'):
            self.say('%s에 도착했습니다!' % PLACES.get(self.goal, '목적지'), kind='start')

    def on_goal(self, msg):
        name, passed = msg.data.split(',')
        self.goal, self.passed = name if name in PLACES else '', passed == '1'

    def on_shape(self, msg):
        self.shape = json.loads(msg.data)

    def on_map_pose(self, msg):
        self.pose = [float(v) for v in msg.data.split(',')]

    def on_setting(self, msg):
        self.setting = float(msg.data)

    def on_pose(self, msg):
        now = time.time()
        self.dist = float(msg.data.split(',')[3])
        self.track = [q for q in self.track if now - q[0] < 0.8] + [(now, self.dist)]

    def speed(self):
        """지금 실제 속도 (cm/s)"""
        q = [v for v in self.track if time.time() - v[0] < 1.0]
        if not self.state.startswith('RUN') or len(q) < 2 or q[-1][0] - q[0][0] < 0.2:
            return 0.0
        return max(0.0, (q[-1][1] - q[0][1]) / (q[-1][0] - q[0][0]))

    def say(self, text, who='car', note='', kind=''):
        with self.lock:
            self.talk.append({'n': len(self.talk) + 1, 'who': who, 'text': text, 'note': note, 'kind': kind,
                              'time': time.strftime('%H시 %M분 %S초')})
        print(('  나: ' if who == 'me' else '  차: ') + text + (' [%s]' % note if note else ''), flush=True)

    def alive(self):
        return time.time() - self.heard < 1.5

    def wait(self, test, sec):
        end = time.time() + sec
        while time.time() < end:
            if test():
                return True
            time.sleep(0.05)
        return test()

    def stop(self, note=''):
        """멈춘 것이 확인될 때까지 다시 보냄"""
        for _ in range(5):
            sent = time.time()
            self.pub_stop.publish(Bool(data=True))
            if self.wait(lambda: self.heard > sent and not self.state.startswith('RUN'), 0.4):
                return self.say('긴급 정지했습니다. 다시 가려면 "출발해"라고 말해 주세요.', note=note, kind='stop')
        self.say('정지를 확인하지 못했습니다! 차를 직접 잡거나 빌드햇 전원을 끄세요.', note=note, kind='stop')

    def button(self, name):
        """버튼은 LLM 을 거치지 않고 바로 실행"""
        self.count += 1
        if name == 'stop':
            threading.Thread(target=self.stop, args=('긴급 정지 버튼',), daemon=True).start()
        elif name == 'start':
            threading.Thread(target=self.start, args=(self.count, '출발 버튼'), daemon=True).start()
        elif name in PLACES:
            threading.Thread(target=self.set_goal, args=(name, True, self.count, '지도에서 선택'), daemon=True).start()
        elif name == 'reset' and not self.state.startswith('RUN'):
            self.pub_reset.publish(Bool(data=True))
            self.say('차가 출발점에 있는 것으로 다시 맞췄습니다.')

    def command(self, text):
        text = text.strip()[:200]
        if not text:
            return
        self.count += 1                                     # 새 명령이 오면 앞의 LLM 대답은 버림
        number, danger = self.count, bool(DANGER.search(text))
        if danger:
            threading.Thread(target=self.stop, args=('정지 단어를 듣고 바로 실행',), daemon=True).start()
        self.say(text, who='me')
        plain = None if danger else quick(text)
        if plain:
            threading.Thread(target=self.act, args=plain + ('', number, '바로 알아들음'), daemon=True).start()
        else:
            threading.Thread(target=self.think, args=(text, number, danger), daemon=True).start()

    def think(self, text, number, danger):
        begin = time.time()
        try:
            action, place, reply = self.llm.ask(text)
        except Exception as e:
            print('[LLM 오류] %s' % e, flush=True)
            if not danger:
                self.say('LLM이 대답하지 못해 아무것도 하지 않았습니다. 버튼은 그대로 쓸 수 있습니다.', kind='warn')
            return
        note = 'LLM 해석: %s · %.1f초' % (NAMES[action], time.time() - begin)
        if number != self.count:
            return                                          # 그 사이 새 명령이 들어옴
        if danger:
            if action == 'start':
                self.say('정지하라는 말이 섞여 있어 출발하지 않았습니다. "출발해"라고 다시 말해 주세요.', note=note, kind='warn')
            else:
                print('  ' + note, flush=True)
        else:
            self.act(action, place, reply, number, note)

    def act(self, action, place, reply, number, note):
        if action == 'stop':
            self.stop(note)
        elif action == 'start':
            self.start(number, note)
        elif action == 'status':
            self.say(self.report(), note=note)
        elif action in ('slower', 'faster'):
            self.change(-4 if action == 'slower' else 4, note)
        elif action == 'goal':
            self.set_goal(place, False, number, note)
        elif action == 'go':
            self.set_goal(place, True, number, note)
        else:
            self.say(reply or '출발, 정지, 상태 확인, 속도 조절을 말씀해 주세요.', note=note)

    def set_goal(self, place, go, number, note=''):
        if not place:
            return self.say('어디로 갈까요? 학교와 집 중에서 골라 주세요.', note=note, kind='ask')
        name = PLACES[place]
        way = name + ('로' if place == 'school' else '으로')
        if not self.alive():
            return self.say('주행 노드가 꺼져 있어 목적지를 정할 수 없습니다.', note=note, kind='warn')
        running = self.state.startswith('RUN')
        if running and self.passed:
            return self.say('이미 T자를 지나서 목적지를 바꿀 수 없습니다.', note=note, kind='warn')
        if number != self.count:
            return
        done = self.state == 'DONE'
        (self.pub_go if go and not running and not done else self.pub_goal).publish(String(data=place))
        if not self.wait(lambda: self.goal == place, 1.5):
            return self.say('목적지를 정하지 못했습니다. 터미널의 문구를 확인하세요.', note=note, kind='warn')
        if running:
            self.say('목적지를 %s 바꿨습니다.' % way, note=note)
        elif done:
            self.say('목적지를 %s 정했습니다. 차를 출발점에 다시 놓고 "출발해"라고 말해 주세요.' % way, note=note)
        elif go and self.wait(lambda: self.state.startswith('RUN'), 1.5):
            self.say('%s 출발합니다!' % way, note=note, kind='start')
        elif go:
            self.say('출발하지 못했습니다. 터미널의 문구를 확인하세요.', note=note, kind='warn')
        else:
            self.say('목적지를 %s 정했습니다. "출발해"라고 말하면 갑니다.' % way, note=note)

    def report(self):
        if not self.alive():
            return '주행 노드가 꺼져 있습니다. 주행 프로그램을 먼저 켜 주세요.'
        return '현재 상태는 "%s"이고 목적지는 %s입니다. 속도 %.0fcm/s, 지금까지 %.0fcm 달렸습니다.' % (
            STATES.get(self.state, self.state), PLACES.get(self.goal, '아직 없음'), self.speed(), self.dist)

    def change(self, step, note):
        if not self.alive() or not self.setting:
            return self.say('주행 노드가 꺼져 있어 속도를 바꿀 수 없습니다.', note=note, kind='warn')
        want = max(14.0, min(30.0, self.setting + step))
        if want == self.setting:
            return self.say('이미 가장 %s 속도입니다 (설정 %.0f).' % ('느린' if step < 0 else '빠른', want), note=note)
        self.pub_speed.publish(String(data='%.0f' % want))
        self.say('속도를 %s습니다. (설정 %.0f → %.0f)' % ('줄였' if step < 0 else '올렸', self.setting, want), note=note)

    def start(self, number, note=''):
        if not self.alive():
            return self.say('주행 노드가 꺼져 있어 출발할 수 없습니다.', note=note, kind='warn')
        if self.state.startswith('RUN'):
            return self.say('이미 달리고 있습니다.', note=note)
        if number != self.count:
            return
        self.pub_run.publish(Bool(data=True))
        if self.wait(lambda: self.state.startswith('RUN'), 1.5):
            self.say({'school': '학교로 출발합니다!', 'home': '집으로 출발합니다!'}.get(
                self.goal, '출발합니다! 갈림길 전까지 학교와 집 중 어디로 갈지 알려 주세요.'), note=note, kind='start')
        elif number == self.count:
            self.say('출발하지 못했습니다. 터미널의 문구를 확인하세요.', note=note, kind='warn')

    def prepare(self):
        """모델을 미리 메모리에 올려 첫 명령이 늦지 않게 함"""
        try:
            ok, found = self.llm.choose()
        except Exception as e:
            self.brain = '연결 안 됨'
            print('[주의] Ollama 연결 실패: %s' % e, flush=True)
            return self.say('LLM(Ollama)에 연결할 수 없습니다. 터미널에서 ollama serve 를 실행하고 다시 켜 주세요. 버튼과 "멈춰"는 쓸 수 있습니다.', kind='warn')
        if not ok:
            self.brain = '모델 없음'
            return self.say('쓸 수 있는 LLM 모델이 없습니다. 설치된 모델: %s' % (', '.join(n for _, n in found) or '없음'), kind='warn')
        try:
            begin = time.time()
            self.llm.ask('안녕')                             # 결과는 쓰지 않음
            self.brain = self.llm.model
            if not self.llm.model.startswith(GOOD_MODELS):
                self.say('지금 LLM(%s)은 한국어를 잘 못합니다. 분명한 명령은 바로 알아듣지만, 돌려 말하면 틀릴 수 있습니다.' % self.llm.model, kind='warn')
            print('LLM 준비 완료: %s (%.1f초)' % (self.llm.model, time.time() - begin), flush=True)
        except Exception as e:
            self.brain = '불러오기 실패'
            print('[주의] LLM 불러오기 실패: %s' % e, flush=True)
            self.say('LLM(%s)을 불러오지 못했습니다. 메모리가 부족할 수 있습니다. 버튼과 "멈춰"는 쓸 수 있습니다.' % self.llm.model, kind='warn')

    def news(self, after):
        with self.lock:
            talk = self.talk[max(0, after):]
        return {'talk': talk, 'last': len(self.talk), 'online': self.alive(), 'running': self.state.startswith('RUN'),
                'state': STATES.get(self.state, self.state or '-') if self.alive() else '주행 노드 꺼짐',
                'speed': round(self.speed()), 'brain': self.brain, 'goal': self.goal, 'pose': self.pose, 'shape': self.shape}


def make_handler(node):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind='application/json', code=200):
            body = body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.send(PAGE, 'text/html')
            elif self.path.startswith('/news?after='):
                after = self.path.split('=')[1]
                self.send(json.dumps(node.news(int(after) if after.isdigit() else 0), ensure_ascii=False))
            else:
                self.send('{}', code=404)

        def do_POST(self):
            size = int(self.headers.get('Content-Length') or 0)
            if 'application/json' not in (self.headers.get('Content-Type') or '') or size > 4000:
                return self.send('{}', code=400)
            try:
                data = json.loads(self.rfile.read(size).decode('utf-8'))
            except ValueError:
                return self.send('{}', code=400)
            if self.path == '/button':
                node.button(str(data.get('name', '')))
            elif self.path == '/command':
                node.command(str(data.get('text', '')))
            self.send('{}')
    return Handler


def main():
    rclpy.init()
    node = Commander()
    try:
        web = http.server.ThreadingHTTPServer(('0.0.0.0', node.port), make_handler(node))
        web.daemon_threads = True
        threading.Thread(target=web.serve_forever, daemon=True).start()
        try:
            ips = subprocess.check_output(['hostname', '-I'], timeout=3).decode().split()
        except Exception:
            ips = []
        ips = [i for i in ips if ':' not in i and not i.startswith('172.17.')] or ['Jetson주소']
        print('\n=== AI 어시스턴트 화면: 노트북 브라우저에서 여세요 ===\n' + '\n'.join('  http://%s:%d' % (i, node.port) for i in ips) + '\n', flush=True)
    except OSError as e:
        print('[주의] 웹 화면을 열 수 없습니다 (포트 %d): %s' % (node.port, e), flush=True)
    threading.Thread(target=node.prepare, daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
