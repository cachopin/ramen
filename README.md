# RAMEN: Relational Agentic Memory & Emergent Network

<div align="center">
  <img src="assets/logo.png" alt="RAMEN Logo" width="200">
</div>

A Python/Streamlit Agentic Knowledge Graph powered by LlamaIndex + GPT-4o + Supabase, featuring Inference-First architecture, emergent schema discovery, and a decision cockpit UI designed to replace Excel-based workflows.

## The Ramen Philosophy: Why We Build

Ramen is a Self-Structuring Knowledge Graph Engine designed to close the "Shadow IT" gap—that space between rigid, slow-moving enterprise systems (ERP/CRM) and the agile but fragmented world of spreadsheets. We believe business data is too fast for upfront schema design. Ramen follows the **Inference-First rule**: the system never blocks a user because a field or relationship type doesn't exist yet; it learns and creates the structure on the fly. By combining LLM-powered planning with semantic deduplication, graph traversal, and emergent ontology discovery, Ramen delivers a living knowledge graph that grows with your business—no weeks of schema modeling, no spreadsheet chaos, just your data, captured and organized as it emerges.

## Quick Start: Live Demo & Walkthrough

### Watch the Demo

See Ramen in action with a real-world Game of Thrones scenario:  
**[Ramen Demo: A Game of Thrones Knowledge Graph](https://youtu.be/j0jxKEYrVyY)**

The demo walks through building a multi-house geopolitical knowledge graph, performing semantic deduplication, and running complex multi-hop traversals to compare military forces.

### Try It Yourself: The Prompt Script

Copy & paste these prompts sequentially into Ramen to recreate the demo:

**Step 1:** At the beginning of our story in 298 AC, House Stark rules the frozen North from their ancient castle, Winterfell. The head of the house is Eddard Stark, and he oversees his loyal family: Robb, Sansa, Arya, Bran, and Rickon

**Step 2:** War is coming, and military strength is everything. House Stark can call upon 20,000 soldiers, while their bannermen, House Umber, provide another 4,000. We need to calculate the total Northern strength and see how it compares to the 60,000 soldiers commanded by House Lannister in the South

**Step 3:** Spies have discovered a group of traitors known as the 'Dreadfort Lords' who have a cruelty rating of 10. We also have a record for House Bolton with 4,000 soldiers. Since the Dreadfort Lords are actually the Boltons, unify these records into one identity so we can track their true threat.

**Step 4:** Dreadfort Lords and Bolton are the same, keep Bolton. Also add House Lannister, since you didn't add it before, and connect it to its military force.

**Step 5:** Lannister and Bolton are allies. Whereas Lannister house is a rival to Stark, Bolton is a traitor to Stark since the Red Wedding event on 300 AC, where Robb Stark was killed by the Lannisters.

**Step 6:** What are the Lannister and its allies combined force?

**Step 7:** What are the Starks and their bannermen or allies combined forces?

---

Expected outcomes: Ramen will auto-create entity types (House, Person, Location, Military Force), merge duplicate records (Dreadfort Lords → Bolton), infer relationship directions, and traverse multi-hop paths to compute aggregate military strength across allied houses.

## Current Limitations (The "Wild West" Phase)

While Ramen's reasoning engine is robust, this version is an isolated architectural prototype. Please note the following known flaws:

- **No Permission Tiering**: The current environment is entirely flat. There is no Role-Based Access Control (RBAC).
- **Global Edit Privileges**: Any user with access to the instance can add, modify, or delete any entity, relationship, or schema definition.
- **Database Vulnerability**: Because permissions are not yet implemented, a single user or action could potentially wipe the entire database of an instance.
- **Security Posture**: Ramen is currently designed for single-user sandboxes or trusted internal environments. It is not yet hardened for public multi-tenant collaboration.

## The Roadmap: Towards an Agentic Action Engine

Our vision is to move from a "Knowledge Graph" to an "Action Graph." Future development will focus on:

- **Prompt-Programmed Logic**: Enabling users to define business rules via natural language (e.g., "When a new Lead is created, automatically link them to the nearest Regional Office and alert the manager").
- **Chained Trigger Events**: Implementing an event-driven architecture where one graph mutation can trigger a sequence of automated logic steps.
- **Governance & Approvals**: Building a "Human-in-the-loop" layer where high-impact actions (like massive set deletions or merges) require explicit administrative approval.
- **External API Integration**: Connecting Ramen to the outside world, allowing the graph to fetch real-time data or trigger actions in external software (Slack, Salesforce, SAP) via bi-directional API hooks.

## 🛑 Contributions

Ramen is currently an experimental project built for utility and exploration. To keep the codebase clean and avoid the administrative overhead of managing external contributors, I am not accepting Pull Requests or external code contributions at this time. You are welcome to fork the project for your own use under the terms of the AGPL v3.

## License

This project is licensed under the **GNU Affero General Public License v3.0** (AGPL-3.0). See [LICENSE.md](LICENSE.md) for the full text.

## Author

**Alejandro Fernandez Rodriguez** — Spain

Copyright © 2026. All rights reserved.
