# Annotation Guide — PS2 Code-Mixed Civic Complaint Triage

This guide defines the department labels, urgency rules, entity tags, and edge-case conventions for Kannada-English (Roman script) civic complaints in Bengaluru.

---

## 1. Department Labels (8 Classes)

| Department | Scope | Examples |
| :--- | :--- | :--- |
| **Roads** | Potholes, broken asphalt, speed breakers, footpath damage, road cave-ins | 1. "Silk Board hatra big pothole 3 days aaytu"<br>2. "Indiranagar 100ft road full gundi ide"<br>3. "Koramangala footpath tiles broken aagide" |
| **Water supply** | No water, low pressure, BWSSB pipe bursts, contaminated/dirty tap water | 1. "Whitefield alli 4 days inda neeru illa"<br>2. "Jayanagar 4th block tap water muddy barthide"<br>3. "BTM Layout pipe leak aagi neeru waste aagthide" |
| **Drainage** | Blocked storm-water drains, overflowing sewage, open manholes, waterlogging | 1. "HSR Sector 2 manhole open ide tumba danger"<br>2. "Bellandur drain overflow aagi road full neeru"<br>3. "Malleswaram gutter block aagi bad smell barthide" |
| **Electricity and streetlights** | Streetlights not working, hanging/live wires, transformer sparks, power outages | 1. "KR Puram bridge hatra streetlights 1 week inda illa"<br>2. "Hebbal bus stop near live wire hang aagthide"<br>3. "Marathahalli transformer spark aagthide bega nodi" |
| **Garbage and sanitation** | Uncollected trash, overflowing bins, illegal dumping, dead animal removal | 1. "Rajajinagar 3rd block kasa 5 days inda collect madilla"<br>2. "Yelahanka park pakka garbage dump tumba ide"<br>3. "JP Nagar dustbin overflow aagide street dogs jasti" |
| **Traffic** | Broken traffic signals, severe gridlock, wrong-side driving, illegal parking | 1. "Tin Factory signal work aagthilla full jam"<br>2. "Silk Board flyover hatra heavy traffic 1 hour aaytu"<br>3. "MG Road no-parking alli cab line aagi nintide" |
| **Parks** | Broken benches, overgrown weeds, damaged play equipment, park gate/lights | 1. "Lalbagh jogging track hatra bench murdu hogide"<br>2. "Cubbon Park kids play area swing broken ide"<br>3. "Banashankari park alli grass tumba beldide" |
| **Other** | Civic issues not fitting above (stray dog menace, noise, hoarding, etc.) | 1. "Vijayanagar alli illegal flex banner haakidare"<br>2. "Domlur night alli loud construction noise aagthide"<br>3. "RT Nagar stray dog menace jasti aagide" |

---

## 2. Urgency Rules (3 Classes)

1. **High**: Immediate safety risk (open manhole, live wire, exposed cable, road collapse, heavy flooding/waterlogging, fallen tree/pole) OR many people/major arterial junction affected (e.g., Silk Board signal outage, transformer fire).
   - *Examples*: `"Hebbal hatra live wire biddide"`, `"HSR open manhole danger ide"`, `"KR Puram underpass full flood aagide"`.
2. **Medium**: Service disruption lasting **more than 2 days** (e.g., 3+ days no water, streetlights off for a week, garbage uncollected for 4 days, recurring pothole).
   - *Examples*: `"BTM alli 4 days inda neeru barthilla"`, `"Jayanagar streetlight 5 days inda off ide"`, `"Indiranagar kasa 3 days aaytu"`.
3. **Low**: Nuisance, minor inconvenience, or cosmetic issue with no immediate safety hazard and duration <= 2 days or unspecified minor issue.
   - *Examples*: `"Park bench paint hogide"`, `"Footpath dust ide clean maadi"`, `"Illegal flex banner near bus stop"`.

---

## 3. Entity Tags (BIO Schema)

- `LOCATION`: Bengaluru neighbourhood or major road/area (e.g., `Silk Board`, `Koramangala`, `BTM Layout`).
- `LANDMARK`: Specific nearby point of reference (e.g., `flyover`, `bus stop`, `metro station`, `Sony Signal`, `temple`).
- `ISSUE`: Core problem phrase (e.g., `pothole`, `gundi`, `no water`, `neeru illa`, `open manhole`, `live wire`, `kasa`, `streetlight`).

---

## 4. Edge Cases & Tie-Breaking

- **Multi-department complaints**: Assign the **primary root cause** (e.g., `"Drainage overflow causing traffic jam at Silk Board"` -> `Drainage`, `High`).
- **Pothole + Waterlogging**: If the post mentions blocked drain / sewage overflow -> `Drainage`; if road crater filled with rainwater -> `Roads`.
- **Missing location**: Leave `location=""` (do not guess); classify department and urgency from issue text.
- **Sarcasm / frustration**: `"Thanks BBMP for free swimming pool on Whitefield road"` -> `Drainage` (waterlogging), `High`.
- **Privacy**: All `@handles`, phone numbers, and emails must be scrubbed to `<USER>`, `<PHONE>`, `<EMAIL>` before annotation.
