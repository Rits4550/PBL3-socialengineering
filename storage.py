import json
from pathlib import Path
PROFILE=Path(__file__).resolve().parent/"data"/"user_context.json"
def load_profile():
 if not PROFILE.exists():return {}
 try:return json.loads(PROFILE.read_text(encoding="utf-8"))
 except (OSError,json.JSONDecodeError):return {}
def save_profile(profile):
 PROFILE.parent.mkdir(parents=True,exist_ok=True)
 if not profile:
  if PROFILE.exists():PROFILE.unlink()
  return
 tmp=PROFILE.with_suffix(".tmp");tmp.write_text(json.dumps(profile,indent=2,ensure_ascii=False),encoding="utf-8");tmp.replace(PROFILE)
def profile_summary(p):
 m=p.get("learning_metadata",{})
 return {"emails_processed":int(m.get("emails_processed",0)),"known_senders":len(p.get("known_senders",[])),"organizations":len(p.get("organizations",[])),"activities":len(p.get("recent_activities",[]))}
