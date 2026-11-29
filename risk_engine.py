from email.utils import parseaddr

URGENT=["urgent","immediately","within 24 hours","account suspended","final warning","act now"]
SENSITIVE_REQUESTS=[
 "enter your password","provide your password","share your password","confirm your password",
 "send us your otp","share your otp","enter the otp","provide the otp","enter the verification code",
 "share the verification code","provide the verification code","send your login credentials",
 "enter your login credentials","provide your bank details"
]
PAYMENT_REQUESTS=["pay now","wire transfer","gift card","bank transfer","processing fee","send payment","payment required","update your billing details"]
TOPIC_HINTS={
 "Shopping and delivery":["order","purchase","shipment","delivery","tracking","package","refund"],
 "Banking and payments":["bank","payment","invoice","transaction","billing","debit","credit"],
 "Education":["university","college","course","assignment","exam","semester","student"],
 "Jobs and careers":["job","application","interview","recruiter","resume","career","hiring"],
 "Account security":["password","security alert","verification","sign in","login","otp","recovery"],
 "Travel":["flight","boarding","hotel","booking","reservation","itinerary","ticket"]
}
ACTIVITY_HINTS={
 "Recent purchase or delivery":["order confirmation","order placed","purchase confirmation","shipped","out for delivery","delivery scheduled"],
 "Account recovery or security event":["password reset","reset your password","security alert","new sign-in","recovery code"],
 "Job application or interview":["application received","interview","application status","job offer","recruiter"],
 "Travel booking":["booking confirmation","flight confirmation","hotel reservation","boarding pass"],
 "Payment or billing activity":["payment received","payment confirmation","invoice","transaction alert","bill due"]
}

def analyze_email(subject,body,sender,profile,ml_probability,authentication_results=""):
    text=f"{subject} {body}".lower()
    sender=(parseaddr(sender)[1] or sender).strip().lower()
    domain=sender.rsplit("@",1)[-1] if "@" in sender else ""
    reasons=[]
    context=0.0
    known={x.get("sender","").lower():x for x in profile.get("known_senders",[])}
    known_domains={x.get("domain","").lower() for x in profile.get("organizations",[]) if x.get("domain")}
    if sender not in known:
        context+=12
        reasons.append("Sender was not observed in learned history; a new sender can still be legitimate.")
    else:
        reasons.append(f"Sender appeared in learned history ({known[sender].get('email_count',1)} messages); familiarity does not prove authenticity.")

    mentioned=[o for o in profile.get("organizations",[]) if o.get("organization","").lower() in text and len(o.get("organization",""))>=4]
    if mentioned and domain and known_domains and domain not in known_domains:
        context+=18
        reasons.append("Message mentions a learned organization but the sender domain differs from learned domains. Verify independently.")

    topic_matches=[topic for topic,words in TOPIC_HINTS.items() if any(w in text for w in words)]
    learned_topics={x.get("topic","") for x in profile.get("communication_topics",[])}
    familiar_topics=[t for t in topic_matches if t in learned_topics]
    if familiar_topics:
        reasons.append("Message topic matches learned communication patterns: "+", ".join(familiar_topics)+".")
    elif topic_matches:
        reasons.append("Message concerns a topic not prominent in learned communication history: "+", ".join(topic_matches)+"; this alone does not make it malicious.")

    for activity,phrases in ACTIVITY_HINTS.items():
        if any(p in text for p in phrases):
            recent={x.get("activity"):x for x in profile.get("recent_activities",[]) if x.get("fresh")}
            if activity in recent:
                reasons.append(f"Email content is consistent with a recent activity signal: {activity}. This contextual match does not establish sender authenticity.")
            else:
                reasons.append(f"Email refers to {activity.lower()}, but no fresh matching activity was learned from the mailbox.")

    if any(t in text for t in URGENT):
        context+=12
        reasons.append("Message uses urgency or pressure language.")
    if any(t in text for t in SENSITIVE_REQUESTS):
        context+=25
        reasons.append("Message appears to ask the recipient to disclose or enter sensitive credentials or codes.")
    if any(t in text for t in PAYMENT_REQUESTS):
        context+=12
        reasons.append("Message appears to request a payment or billing action; verify through an official channel.")
    auth=authentication_results.lower()
    if any(x in auth for x in ["spf=fail","dkim=fail","dmarc=fail"]):
        context+=25
        reasons.append("Available authentication headers contain an SPF, DKIM or DMARC failure.")

    context=min(100,context)
    ml=max(0,min(100,float(ml_probability)*100))
    combined=.8*ml+.2*context
    if any(t in text for t in SENSITIVE_REQUESTS):
        combined=max(combined,70)
    if combined>=70:
        level="HIGH"
        action="Do not click links, open attachments or share credentials/OTPs. Verify through a known official channel."
    elif combined>=40:
        level="MEDIUM"
        action="Pause and independently verify the sender and request before acting."
    else:
        level="LOW"
        action="No strong risk signal was identified. This does not prove the email is safe; inspect links and sender carefully."
    reasons.insert(0,f"Content model phishing probability: {ml:.1f}%.")
    reasons.append(f"Context risk score: {context:.1f}/100.")
    return {"ml_probability":round(ml,2),"context_score":round(context,2),
            "combined_score":round(combined,2),"risk_level":level,
            "reasons":reasons,"recommendation":action}
