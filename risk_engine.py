from email.utils import parseaddr
URGENT=["urgent","immediately","within 24 hours","account suspended","final warning","act now"]
SENSITIVE=["password","one-time password","otp","verification code","bank details","login credentials"]
PAYMENT=["payment","wire transfer","gift card","bank transfer","pay now","processing fee"]
def analyze_email(subject,body,sender,profile,ml_probability,authentication_results=""):
 text=f"{subject} {body}".lower();sender=(parseaddr(sender)[1] or sender).strip().lower();domain=sender.rsplit("@",1)[-1] if "@" in sender else ""
 reasons=[];context=0.0;known={x.get("sender","").lower():x for x in profile.get("known_senders",[])}
 domains={x.get("domain","").lower() for x in profile.get("organizations",[]) if x.get("domain")}
 if sender not in known:context+=12;reasons.append("Sender was not observed in learned history; a new sender can still be legitimate.")
 else:reasons.append(f"Sender appeared in learned history ({known[sender].get('email_count',1)} messages); familiarity does not prove authenticity.")
 mentioned=[o for o in profile.get("organizations",[]) if o.get("organization","").lower() in text]
 if mentioned and domain and domains and domain not in domains:context+=18;reasons.append("Message mentions a learned organization but sender domain differs from its learned domain. Verify independently.")
 if any(t in text for t in URGENT):context+=12;reasons.append("Message uses urgency or pressure language.")
 if any(t in text for t in SENSITIVE):context+=25;reasons.append("Message appears to request credentials, an OTP or sensitive information.")
 if any(t in text for t in PAYMENT):context+=12;reasons.append("Message contains a payment-related request; verify through an official channel.")
 auth=authentication_results.lower()
 if any(x in auth for x in ["spf=fail","dkim=fail","dmarc=fail"]):context+=25;reasons.append("Available authentication headers contain an SPF, DKIM or DMARC failure.")
 context=min(100,context);ml=max(0,min(100,float(ml_probability)*100));combined=.8*ml+.2*context
 if any(t in text for t in SENSITIVE):combined=max(combined,70)
 if combined>=70:level="HIGH";action="Do not click links, open attachments or share credentials/OTPs. Verify through a known official channel."
 elif combined>=40:level="MEDIUM";action="Pause and independently verify the sender and request before acting."
 else:level="LOW";action="No strong risk signal was identified. This does not prove the email is safe; inspect links and sender carefully."
 reasons.insert(0,f"Content model phishing probability: {ml:.1f}%.");reasons.append(f"Context risk score: {context:.1f}/100.")
 return {"ml_probability":round(ml,2),"context_score":round(context,2),"combined_score":round(combined,2),"risk_level":level,"reasons":reasons,"recommendation":action}
