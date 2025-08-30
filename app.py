import os,re,json
from datetime import datetime
from typing import List, Dict, Tuple
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification
from flask_sqlalchemy import SQLAlchemy
import torch
from pythainlp import word_tokenize
from pythainlp.corpus.common import thai_words

MODEL_DIR=os.environ.get("MODEL_DIR","./results/checkpoint-3750")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
SECRET_KEY=os.environ.get("SECRET_KEY","change-me-please")
DATABASE_URL=os.environ.get("DATABASE_URL","sqlite:///predictions.db")
STRICT_THAI_ONLY=os.environ.get("STRICT_THAI_ONLY","1")=="1"
THAI_RATIO_THRESHOLD=float(os.environ.get("THAI_RATIO_THRESHOLD","0.8"))
MIN_CHARS=int(os.environ.get("MIN_CHARS","2"))
MIN_DICT_WORDS=int(os.environ.get("MIN_DICT_WORDS","1"))
MIN_DICT_RATIO=float(os.environ.get("MIN_DICT_RATIO","0.3"))
MAX_REPEAT_RUN=int(os.environ.get("MAX_REPEAT_RUN","4"))

app=Flask(__name__); app.config["SECRET_KEY"]=SECRET_KEY
app.config["SQLALCHEMY_DATABASE_URI"]=DATABASE_URL
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"]=False
db=SQLAlchemy(app)
THAI_WORDS=thai_words()

class Prediction(db.Model):
  id=db.Column(db.Integer,primary_key=True)
  text=db.Column(db.Text,nullable=False)
  label=db.Column(db.String(64),nullable=False)
  distribution_json=db.Column(db.Text,nullable=False)
  client=db.Column(db.String(128),nullable=True)
  created_at=db.Column(db.DateTime,default=datetime.utcnow,nullable=False)
  def to_dict(self):
    return {"id":self.id,"text":self.text,"label":self.label,"distribution":json.loads(self.distribution_json),"client":self.client,"created_at":self.created_at.isoformat()+"Z"}

with app.app_context(): db.create_all()

def load_model(model_dir:str):
  try:
    cfg=AutoConfig.from_pretrained(model_dir)
    tokenizer=AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE); model.eval()
    id2label=getattr(cfg,"id2label",None)
    if not id2label or not isinstance(id2label,dict) or len(id2label)==0:
      labels_env=os.environ.get("LABELS")
      if labels_env:
        parts=[p.strip() for p in labels_env.split(",")]; id2label={i:parts[i] for i in range(len(parts))}
      else:
        id2label={0:"ลบ",1:"กลาง",2:"บวก"}
    id2label={int(k):v for k,v in id2label.items()}
    return tokenizer,model,id2label
  except Exception as e:
    raise RuntimeError(f"โหลดโมเดลไม่สำเร็จจาก: {model_dir}\nรายละเอียด: {e}")

tokenizer,model,id2label=load_model(MODEL_DIR)

THAI_BLOCK=(0x0E00,0x0E7F)
THAI_VOWELS_MARKS=set("ะาิีึืุูเแโใไ็่้๊๋์–—ํ์ฯๆ๐๑๒๓๔๕๖๗๘๙")
def is_thai_char(ch:str)->bool:
  c=ord(ch); return THAI_BLOCK[0]<=c<=THAI_BLOCK[1]
def is_allowed_punct(ch:str)->bool:
  return ch.isspace() or ch in ".,!?;:()[]{}'\"-–—…•ๆฯ์๐๑๒๓๔๕๖๗๘๙0123456789"

def validate_thai(text:str)->Tuple[bool,str]:
  if not text or not text.strip(): return False,"กรุณาพิมพ์ข้อความก่อนวิเคราะห์"
  if not any(is_thai_char(c) for c in text): return False,"ระบบรับเฉพาะข้อความภาษาไทยเท่านั้น"
  if STRICT_THAI_ONLY:
    for c in text:
      if is_thai_char(c) or is_allowed_punct(c): continue
      if c.isascii(): return False,"ระบบรับเฉพาะภาษาไทยเท่านั้น"
      return False,"ระบบรับเฉพาะภาษาไทยเท่านั้น"
    return True,""
  thai_count=sum(1 for c in text if is_thai_char(c)); total=len(text)
  if (thai_count/total if total else 0.0) < THAI_RATIO_THRESHOLD:
    return False,f"โปรดใช้ข้อความภาษาไทยเป็นหลัก (ต้องมีอักขระไทย ≥ {int(THAI_RATIO_THRESHOLD*100)}%)"
  return True,""


def _has_only_vowels_marks(t:str)->bool:
  chars=[c for c in t if not c.isspace()]
  return len(chars)>0 and all((c in THAI_VOWELS_MARKS) for c in chars)
def _keyboard_mash_pattern(t:str)->bool:
  bad=["ฟหกด","ดกหฟ","สวผ","ผวส","กดฟห","ดหฟก","ฟหกดด"]
  norm=re.sub(r"\s+","",t)
  return any(b in norm for b in bad)

def is_meaningful(text:str)->Tuple[bool,str]:
  t=text.strip()
  if len(t)<MIN_CHARS: return False,"ข้อความสั้นเกินไป กรุณาพิมพ์ให้ยาวกว่านี้"
  if _has_only_vowels_marks(t): return False,"ไม่ควรเป็นแต่สระหรือวรรณยุกต์เพียงอย่างเดียว"
  if _keyboard_mash_pattern(t): return False,"ข้อความดูเหมือนพิมพ์มั่วบนคีย์บอร์ด"
  if not re.search(r"[ก-ฮ]",t): return False,"ข้อความควรมีตัวอักษรไทยที่มีความหมาย"
  tokens=[w for w in word_tokenize(t,engine="newmm") if w.strip()]
  if len(tokens)==0: return False,"ข้อความไม่พบหน่วยคำภาษาไทยที่ชัดเจน"
  dict_matches=[w for w in tokens if (w in THAI_WORDS and len(w)>1)]
  dict_ratio=len(dict_matches)/len(tokens)
  if len(dict_matches)>=MIN_DICT_WORDS or dict_ratio>=MIN_DICT_RATIO: return True,""
  return False,"ข้อความยังไม่ชัดว่าเป็นประโยค/คำไทยที่มีความหมาย (โปรดลองใหม่)"

@torch.no_grad()
def predict(text:str):
  inputs=tokenizer(text,truncation=True,padding=True,return_tensors="pt",max_length=256).to(DEVICE)
  outputs=model(**inputs); logits=outputs.logits
  probs=torch.softmax(logits,dim=-1).squeeze(0).cpu().tolist()
  pred=int(torch.argmax(logits,dim=-1).item()); label=id2label.get(pred,str(pred))
  dist=[{"label":id2label[i],"prob":float(probs[i])} for i in range(len(probs))]; dist.sort(key=lambda x:x["prob"],reverse=True)
  return label,dist

def save_history_session(text:str,label:str,dist:List[Dict]):
  hist=session.get("history",[]); hist.insert(0,{"text":text,"label":label,"distribution":dist,"ts":datetime.utcnow().isoformat()+"Z"})
  session["history"]=hist[:20]
def save_history_db(text:str,label:str,dist:List[Dict],client_id:str=None):
  rec=Prediction(text=text,label=label,distribution_json=json.dumps(dist,ensure_ascii=False),client=client_id)
  db.session.add(rec); db.session.commit(); return rec.id

@app.route("/",methods=["GET"])
def index(): return render_template("index.html",history=session.get("history",[]))

@app.route("/predict",methods=["POST"])
def predict_form():
  text=request.form.get("text","").strip()
  ok,msg=validate_thai(text)
  if not ok: return render_template("index.html",error=msg,history=session.get("history",[]))
  ok,msg=is_meaningful(text)
  if not ok: return render_template("index.html",error=msg,history=session.get("history",[]))
  try:
    label,dist=predict(text); save_history_session(text,label,dist)
    client_id=session.get("_id") or request.remote_addr; save_history_db(text,label,dist,client_id=str(client_id))
    return render_template("index.html",text=text,label=label,dist=dist,history=session.get("history",[]))
  except Exception as e:
    return render_template("index.html",error=f"เกิดข้อผิดพลาดระหว่างวิเคราะห์: {e}",history=session.get("history",[]))

@app.route("/api/predict",methods=["POST"])
def predict_api():
  data=request.get_json(silent=True) or {}
  text=str(data.get("text","")).strip()
  ok,msg=validate_thai(text)
  if not ok:
    return jsonify({"error":msg}),400
  ok,msg=is_meaningful(text)
  if not ok:
    return jsonify({"error":msg}),400
  try:
    label,dist=predict(text)
    save_history_session(text,label,dist)
    client_id=session.get("_id") or request.remote_addr
    rec_id=save_history_db(text,label,dist,client_id=str(client_id))
    return jsonify({"label":label,"distribution":dist,"device":DEVICE,"record_id":rec_id})
  except Exception as e:
    return jsonify({"error":str(e)}),500

@app.route("/history",methods=["GET"])
def history_page():
  rows=Prediction.query.order_by(Prediction.id.desc()).limit(50).all()
  return render_template("history.html",db_rows=[r.to_dict() for r in rows],session_hist=session.get("history",[]))

@app.route("/history/clear",methods=["POST"])
def clear_history():
  session["history"]=[]; return redirect(url_for("index"))

if __name__=="__main__":
  app.run(host="0.0.0.0",port=int(os.environ.get("PORT",8000)),debug=True)
