import base64, os
from datetime import datetime,timedelta,timezone
from email.utils import parseaddr,parsedate_to_datetime
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
ROOT=Path(__file__).resolve().parent
SCOPES=["https://www.googleapis.com/auth/gmail.readonly"]
def dec(s):
 try:return base64.urlsafe_b64decode(s+"="*(-len(s)%4)).decode("utf-8","replace")
 except Exception:return ""
def body(payload):
 plain=[]; html=[]
 def walk(p):
  d=(p.get("body") or {}).get("data")
  if d:
   v=dec(d)
   if p.get("mimeType")=="text/plain":plain.append(v)
   elif p.get("mimeType")=="text/html":html.append(v)
  for c in p.get("parts",[]) or []:walk(c)
 walk(payload)
 if plain:return "\n".join(plain)
 if html:
  import re
  from html import unescape
  return re.sub(r"\s+"," ",unescape(re.sub(r"<[^>]+>"," "," ".join(html)))).strip()
 return ""
class GmailClient:
 def __init__(self,path="credentials.json"):
  p=Path(path).expanduser(); self.credentials_path=p if p.is_absolute() else ROOT/p
  self.token_path=ROOT/"token.json"; self.service=None
 @staticmethod
 def delete_saved_token():
  p=ROOT/"token.json"
  if p.exists():p.unlink()
 def authenticate(self):
  if not self.credentials_path.exists():raise FileNotFoundError("OAuth Desktop client JSON missing. Save it as credentials.json in project root.")
  creds=None
  if self.token_path.exists():
   try:creds=Credentials.from_authorized_user_file(str(self.token_path),SCOPES)
   except Exception:pass
  if creds and creds.expired and creds.refresh_token:creds.refresh(Request())
  if not creds or not creds.valid:
   flow=InstalledAppFlow.from_client_secrets_file(str(self.credentials_path),SCOPES)
   creds=flow.run_local_server(port=0,access_type="offline",prompt="consent")
  self.token_path.write_text(creds.to_json(),encoding="utf-8")
  try:os.chmod(self.token_path,0o600)
  except OSError:pass
  self.service=build("gmail","v1",credentials=creds,cache_discovery=False)
 def fetch_recent_messages(self,limit=1000):
  if self.service is None:self.authenticate()
  after=int((datetime.now(timezone.utc)-timedelta(days=90)).timestamp())
  query=f"after:{after} -in:spam -in:trash"; out=[]; page=None
  while len(out)<limit:
   data=self.service.users().messages().list(userId="me",q=query,maxResults=min(100,limit-len(out)),pageToken=page).execute()
   refs=data.get("messages",[])
   if not refs:break
   for ref in refs:
    if len(out)>=limit:break
    raw=self.service.users().messages().get(userId="me",id=ref["id"],format="full").execute()
    hs={h.get("name","").lower():h.get("value","") for h in raw.get("payload",{}).get("headers",[])}
    name,sender=parseaddr(hs.get("from","")); _,to=parseaddr(hs.get("to",""))
    try:
     dt=parsedate_to_datetime(hs.get("date",""))
     if dt.tzinfo is None:dt=dt.replace(tzinfo=timezone.utc)
    except Exception:dt=datetime.fromtimestamp(int(raw.get("internalDate","0"))/1000,tz=timezone.utc)
    labels=raw.get("labelIds",[])
    out.append({"id":raw.get("id",""),"thread_id":raw.get("threadId",""),"sender_name":name,"sender":sender.lower(),"recipient":to.lower(),"subject":hs.get("subject",""),"date":dt.isoformat(),"body":body(raw.get("payload",{})),"labels":labels,"direction":"sent" if "SENT" in labels else "received","authentication_results":hs.get("authentication-results","")})
   page=data.get("nextPageToken")
   if not page:break
  return out
