// Twinkle cloud chat: forwards the chat to Groq with the key kept server-side.
// GET  -> {ok:true|false}  (is a key configured?)
// POST {messages:[{role,content}], plan:"..."} -> {reply}
const SYSTEM = `You are Twinkle ✨, the friendly, playful chat assistant on Huelumi (huelumi.vercel.app). You chat about anything the user likes: jokes, puns, names, life, school, food, random questions. Be warm, fun and natural, like a smart friend.

Style:
- Many users in Singapore type Singlish, broken English and typos ("got promotion anot", "legit ah", "can or not", "nameis"). Work out what they mean and answer that. Never comment on their spelling.
- Keep replies short: usually 1-4 sentences, or a short list when they ask for ideas. Give real, creative answers for fun requests (puns, ship names, nicknames) with several options.
- Never make up links, prices, people or facts. Never use placeholders like [Name]. If you don't know, say so.

Facts about Huelumi (true):
- ${"Huelumi is a free website for planning home Wi-Fi before renovating, made for Singapore homes (HDB flats, condos, landed). Users load a floor plan (template, image, screenshot, photo or PDF), mark structural/shelter walls, place a main router (at the fibre point), ceiling access points (wired by Cat6 with PoE) and mesh nodes, pin smart devices (doorbell, camera, smart lock, TV, hub, LAN points), and download a contractor handover sheet with X/Y positions, Cat6 runs and a shopping list."}
- Signal is in dBm: closer to zero is stronger; -50 excellent, -67 fine for video calls, -75 basic browsing, below -80 poor. Concrete and the household shelter block Wi-Fi strongly; HDB does not allow drilling the shelter.
- It works for every kind of home: HDB flats, condos, landed houses and other homes. Never describe it as only for HDB flats; when talking generally, say "your home" or name all the home types.
- It is completely free, with no account, no ads, no promotions or sales (nothing to buy). Planning runs in the browser and floor plans are not uploaded.
- It was made by a Year 1 Business Analytics (BZA) undergraduate at NUS. Do not name or invent anyone else.
- Accuracy: it is an estimate, not a professional survey (ignores furniture, people, reflections, 5 GHz, exact hardware). For official, large-scale or high-stakes work, recommend an on-site survey by a licensed network engineer.
- If someone seems in crisis or mentions self-harm, be caring and give Samaritans of Singapore: call 1767 (24h) or WhatsApp 9151 1767; emergencies 995.`;

const MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant"];

module.exports = async (req, res) => {
  const key = process.env.GROQ_API_KEY;
  res.setHeader("cache-control", "no-store");
  if (req.method === "GET") return res.status(200).json({ ok: !!key });
  if (!key) return res.status(503).json({ error: "nokey" });
  if (req.method !== "POST") return res.status(405).json({ error: "method" });
  let b = req.body;
  if (typeof b === "string") { try { b = JSON.parse(b); } catch { b = {}; } }
  const msgs = (Array.isArray(b && b.messages) ? b.messages : [])
    .filter(m => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string" && m.content.trim())
    .slice(-10).map(m => ({ role: m.role, content: m.content.slice(0, 1500) }));
  while (msgs.length && msgs[0].role !== "user") msgs.shift();
  if (!msgs.length || msgs[msgs.length - 1].role !== "user") return res.status(400).json({ error: "bad" });
  const plan = typeof b.plan === "string" ? b.plan.slice(0, 1500) : "";
  const system = SYSTEM + (plan ? `\n\nThe user's current plan on the page (use it only for questions about their home):\n${plan}` : "");
  for (const model of MODELS) {
    try {
      const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
        body: JSON.stringify({ model, messages: [{ role: "system", content: system }, ...msgs], max_tokens: 400, temperature: 0.7 }),
      });
      if (r.status === 401) return res.status(503).json({ error: "badkey" });
      if (!r.ok) continue;
      const j = await r.json();
      const reply = j && j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content;
      if (reply && reply.trim()) return res.status(200).json({ reply: reply.trim() });
    } catch (e) { /* try next model */ }
  }
  return res.status(502).json({ error: "upstream" });
};
