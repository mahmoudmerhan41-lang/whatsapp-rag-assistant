"""WhatsApp RAG assistant: cited answers from a small knowledge base."""
from __future__ import annotations
import math, re
from collections import Counter
from dataclasses import dataclass

SYNONYMS={"delivery":["arrive","orders"],"shipping":["arrive","orders"],"deliver":["arrive"]}
STOP={"the","a","an","is","are","what","how","do","does","i","you","to","of","in","on","for","and","or"}
def tokens(text): return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

@dataclass
class Chunk:
    source: str
    text: str

class KnowledgeBase:
    def __init__(self, documents: dict[str,str], chunk_size: int=45):
        self.chunks=[]
        for source, text in documents.items():
            words=text.split()
            for i in range(0,len(words),chunk_size):
                self.chunks.append(Chunk(source," ".join(words[i:i+chunk_size])))
        self.df=Counter()
        for c in self.chunks: self.df.update(set(tokens(c.text)))
    def _vec(self,text):
        counts=Counter(tokens(text)); n=max(len(self.chunks),1)
        return {t:(1+math.log(c))*math.log((n+1)/(self.df.get(t,0)+1)) for t,c in counts.items()}
    @staticmethod
    def _cosine(a,b):
        dot=sum(a[t]*b.get(t,0) for t in a)
        na=math.sqrt(sum(v*v for v in a.values())); nb=math.sqrt(sum(v*v for v in b.values()))
        return dot/(na*nb) if na and nb else 0.0
    def search(self,query,k=3):
        expanded=query+" "+" ".join(w for t in tokens(query) for w in SYNONYMS.get(t,[]))
        q=self._vec(expanded)
        ranked=sorted(((self._cosine(q,self._vec(c.text)),c) for c in self.chunks),reverse=True,key=lambda x:x[0])
        return [(round(s,3),c) for s,c in ranked[:k] if s>0]

class WhatsAppRAGAssistant:
    def __init__(self,kb,threshold=0.12):
        self.kb=kb; self.threshold=threshold
    def answer(self,question):
        hits=self.kb.search(question)
        if not hits or hits[0][0]<self.threshold:
            return {"reply":"I could not find a reliable answer, so I am handing this to a human agent.","handoff":True,"citations":[],"confidence":hits[0][0] if hits else 0.0}
        score,chunk=hits[0]
        return {"reply":f"{chunk.text} [{chunk.source}]","handoff":False,
                "citations":[c.source for _,c in hits],"confidence":score}
    @staticmethod
    def parse_webhook(payload):
        """Extract (sender, text) from a WhatsApp Cloud API style payload."""
        try:
            msg=payload["entry"][0]["changes"][0]["value"]["messages"][0]
            return msg["from"], msg["text"]["body"]
        except (KeyError,IndexError,TypeError):
            return None,None

DEMO_DOCS={
 "shipping-policy":"Orders inside Cairo arrive within two working days. Orders to other governorates arrive within three to five working days. Cash on delivery is available.",
 "returns-policy":"Customers may return unused items within fourteen days with the original receipt. Refunds are issued to the original payment method within seven days.",
 "support-hours":"Customer support works Saturday to Thursday from nine in the morning until nine in the evening Cairo time.",
}
if __name__=="__main__":
    bot=WhatsAppRAGAssistant(KnowledgeBase(DEMO_DOCS))
    for q in ["How long does delivery to Cairo take?","Can I return an unused item?","Do you sell cars?"]:
        print(q,"->",bot.answer(q))
