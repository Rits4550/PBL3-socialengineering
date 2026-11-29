import re
from collections import Counter,defaultdict
from datetime import datetime,timezone
TOPICS={"Shopping and delivery":["order","purchase","shipment","shipped","delivery","tracking","package","refund","return"],"Banking and payments":["bank","payment","invoice","transaction","billing","paid","debit","credit","statement"],"Education":["university","college","course","assignment","exam","semester","student","admission","class"],"Jobs and careers":["job","application","interview","recruiter","resume","career","offer letter","hiring"],"Account security":["password","security alert","verification","sign in","login","one-time","otp","recovery"],"Travel":["flight","boarding","hotel","booking","reservation","itinerary","ticket","check-in"]}
ACTIVITIES={"Recent purchase or delivery":["order confirmation","order placed","purchase confirmation","shipped","out for delivery","delivery scheduled"],"Account recovery or security event":["password reset","reset your password","security alert","new sign-in","recovery code"],"Job application or interview":["application received","interview","application status","job offer","recruiter"],"Travel booking":["booking confirmation","flight confirmation","hotel reservation","boarding pass"],"Payment or billing activity":["payment received","payment confirmation","invoice","transaction alert","bill due"]}
def dt(s):
 try:
  d=datetime.fromisoformat(s.replace("Z","+00:00"));return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
 except Exception:return datetime.now(timezone.utc)
def domain(s):return s.rsplit("@",1)[-1].lower() if "@" in s else ""
def learn_profile(messages):
 incoming=[m for m in messages if m.get("direction")!="sent" and m.get("sender")]; sent=[m for m in messages if m.get("direction")=="sent"]
 counts=Counter(m["sender"].lower() for m in incoming); dates=defaultdict(list)
 for m in incoming:dates[m["sender"].lower()].append(dt(m.get("date","")))
 senders=[]
 for s,n in counts.most_common(100):
  ds=dates[s];senders.append({"sender":s,"email_count":n,"confidence":round(min(.95,.25+.07*n),2),"first_seen":min(ds).isoformat(),"last_seen":max(ds).isoformat(),"status":"recurring" if n>=3 else "observed"})
 dc=Counter(domain(m["sender"]) for m in incoming if domain(m["sender"]) not in {"gmail.com","googlemail.com","outlook.com","hotmail.com","yahoo.com"}); dd=defaultdict(list)
 for m in incoming:
  d=domain(m.get("sender",""))
  if d in dc:dd[d].append(dt(m.get("date","")))
 orgs=[{"organization":d.split(".")[0].replace("-"," ").title(),"domain":d,"email_count":n,"confidence":round(min(.95,.35+.06*n),2),"last_seen":max(dd[d]).isoformat(),"evidence":"Inferred from repeated incoming sender-domain observations."} for d,n in dc.most_common(40)]
 tc=Counter();td=defaultdict(list);ac=Counter();ad=defaultdict(list)
 for m in incoming:
  text=(m.get("subject","")+" "+m.get("body","")[:5000]).lower(); when=dt(m.get("date",""))
  for topic,words in TOPICS.items():
   if any(re.search(r"\b"+re.escape(w)+r"\b",text) for w in words):tc[topic]+=1;td[topic].append(when)
  for activity,phrases in ACTIVITIES.items():
   if any(p in text for p in phrases):ac[activity]+=1;ad[activity].append(when)
 topics=[{"topic":t,"email_count":n,"confidence":round(min(.95,.3+.06*n),2),"last_seen":max(td[t]).isoformat(),"method":"Phrase evidence from actual received email"} for t,n in tc.most_common()]
 now=datetime.now(timezone.utc);activities=[]
 for a,n in ac.most_common():
  last=max(ad[a]);age=max(0,(now-last).days);fresh=max(0,1-age/90)
  activities.append({"activity":a,"evidence_count":n,"confidence":round(min(.95,.25+.08*n)*fresh,2),"last_seen":last.isoformat(),"age_days":age,"fresh":age<=30,"evidence":"Derived from matching phrases; verify before relying on it."})
 try:
  import spacy
  nlp=spacy.load("en_core_web_sm"); ents=Counter()
  for m in incoming:
   doc=nlp((m.get("subject","")+" "+m.get("body","")[:1800])[:2200]);ents.update(e.text.strip() for e in doc.ents if e.label_=="ORG" and len(e.text.strip())>2)
  for name,n in ents.most_common(20):
   if not any(x["organization"].lower()==name.lower() for x in orgs):orgs.append({"organization":name,"domain":"","email_count":n,"confidence":round(min(.85,.25+.05*n),2),"last_seen":now.isoformat(),"evidence":"Organization extracted by spaCy from actual emails."})
 except (ImportError,OSError):pass
 return {"profile_version":"1.0","learning_period_days":90,"known_senders":senders,"organizations":orgs,"communication_topics":topics,"recent_activities":activities,"learning_metadata":{"emails_processed":len(messages),"received_emails":len(incoming),"sent_emails":len(sent),"last_updated":now.isoformat(),"learning_method":"Local sender frequency, recency, phrase-based topics/activity and optional spaCy NER"}}
