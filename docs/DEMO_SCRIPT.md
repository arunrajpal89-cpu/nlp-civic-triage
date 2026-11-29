# 3-Minute Demo Video Script

**Setup before recording:** double-click `start_project.bat`, wait for the browser at http://127.0.0.1:8000,
send one throw-away complaint so the models are loaded (the first request is slow). Use screen recording (Win + G or OBS), 1920×1080.

| Time | Screen | Say |
|---|---|---|
| 0:00–0:15 | Dashboard, Triage tab | "Bengaluru citizens complain in mixed Kannada–English. Our system reads these posts, routes them to the right department, ranks urgency, and groups duplicates." |
| 0:15–0:45 | Type **Silk Board hatra huge pothole, 3 days aaytu** → Route | "Department Roads, urgency Medium, location Silk Board. Each word is tagged English or Kannada, slang is normalised — *hatra* becomes *near* — and transliterated to Kannada script." |
| 0:45–1:05 | Type **live wire road mele bidde ide near Koramangala school** | "A live wire near a school is High urgency — and our safety net guarantees phrases like live wire or open manhole are always High." |
| 1:05–1:20 | Type **jj** | "Gibberish is rejected instead of being forced into a department." |
| 1:20–1:35 | Switch Classical ↔ Transformer, re-run one example | "Every task compares a classical method with a transformer." |
| 1:35–2:05 | Map & Clusters tab, filter Urgency = High | "Each bubble is a locality: size is the number of complaints, colour the most urgent one. Click one to see every issue group there; these are the model's predictions on held-out posts." |
| 2:05–2:40 | Model Results tab | "On template data the classical model scores 1.0 — but that's template overlap. On 160 real Reddit posts it's 0.66 for department and 0.63 for urgency after our evidence rules; fine-tuned BERT only reaches 0.53. We report those honest numbers first." |
| 2:40–3:00 | Back to Triage | "Next steps: human-labelled real data, learning urgency from real posts, and more real code-mixed data. Thank you." |

Keep it under 3:00. If a request is slow, cut the pause in editing.
