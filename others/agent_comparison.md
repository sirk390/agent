# `agent.py` vs. autres implémentations d'agents — analyse comparative

> Comparaison ancrée sur le **code source réel** (téléchargé et mesuré en juin 2026), pas de mémoire.
> Sujet : où se situe `agent.py` (agent *code-as-action* concurrent) face aux frameworks connus.

## Frameworks comparés

| Famille | Frameworks | Format d'action |
|---|---|---|
| **Code-as-action** | `agent.py`, OpenHands/CodeAct, smolagents, Voyager | le LLM écrit du code exécutable |
| **Tool-calling JSON** | Hermes (Nous Research), OpenHands (outils), SWE-agent | appels d'outils structurés |

Sources :
- [NousResearch/Hermes-Function-Calling](https://github.com/NousResearch/Hermes-Function-Calling)
- [huggingface/smolagents](https://github.com/huggingface/smolagents)
- [All-Hands-AI/agent-sdk](https://github.com/All-Hands-AI/agent-sdk) (le cœur d'OpenHands a migré ici)
- [SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent)
- [MineDojo/Voyager](https://github.com/MineDojo/Voyager)

---

## 1. Tailles de prompts (mesurées sur les sources)

| Framework | System prompt de base | + injecté dynamiquement | Format outils |
|---|---|---|---|
| **SWE-agent** | **~15 tok** (1 phrase) | instance_template (la tâche) | function-calling natif + ACI |
| **Hermes** | ~620 tok (scaffold) | `{tools}` schémas + `{examples}` ~600 tok + `{schema}` pydantic | JSON dans `<tool_call>` |
| **`agent.py`** | **~1163 tok** (`SYSTEM`) | +172 (`DEFAULT_ROLE`) + `describe_namespace` (signatures live) + `system_info` | **signatures Python live** |
| **Voyager** | ~726 tok (action_template) | `{programs}` = skills récupérés par embedding | code JS + skill library |
| **OpenHands** | ~2796 tok (system_prompt.j2) | + `soul` + security + model_specific + schémas d'outils | JSON tool schemas |
| **smolagents** | **~4263 tok** (code_agent.yaml) | + `to_code_prompt()` par outil + managed_agents | signatures Python (gros few-shot) |

Mesures exactes `agent.py` : `SYSTEM` = 4655 chars / ~1163 tok ; `DEFAULT_ROLE` = 688 chars / ~172 tok.

**Deux écoles opposées :**
- **SWE-agent** : system prompt quasi vide, toute l'intelligence dans **les outils / l'ACI** (Agent-Computer Interface).
- **smolagents / OpenHands** : gros system prompts (4–11k chars) bourrés de règles et de few-shot.
- **`agent.py` est au milieu (~1300 tok)** : sobre et sain pour du code-as-action.

---

## 2. « Auto-création de skill » — c'est Voyager, PAS Hermes

**Hermes n'a aucune auto-création de skill.** Vérifié dans `prompt_assets/sys_prompt.yml`. Son seul mécanisme proche est un fallback `code_interpreter` quand aucun outil ne correspond :

```
If the provided function signatures doesn't have the function you must call,
you may write executable python code in markdown syntax and call code_interpreter()
function as follows:
<tool_call>
{"name": "code_interpreter", "arguments": {"code_markdown": <python-code>}}
</tool_call>
```

Hermes est du **tool-calling JSON strict et séquentiel** : « *You can call only one function at a time* », « *call one function at a time please* ». Pas de sous-agents, pas de skill library, pas de persistance.

### La vraie skill self-creation : Voyager (2 prompts couplés)

Voyager **génère du code → le fait auto-décrire → l'indexe par embedding → réinjecte les skills pertinents** au tour suivant.

**(a) `skill.txt`** — fait écrire la *description* de la fonction générée (servira à l'indexer/retrouver par embedding) :
```
You are a helpful assistant that writes a description of the given function...
1) Do not mention the function name.
4) Try to summarize the function in no more than 6 sentences.
5) Your response should be a single line of text.
```

**(b) `action_template.txt`** — réinjecte les skills via `{programs}` et impose la réutilisabilité :
```
Here are some useful programs written with Mineflayer APIs.
{programs}
...
3) Your function will be reused for building more complex functions.
   Therefore, you should make it generic and reusable...
11) Name your function in a meaningful way (can infer the task from the name).
```

➡️ **C'est la pièce qui manque à `agent.py`** : il écrit dans `files/` mais sans (1) auto-description, (2) indexation par embedding, (3) ré-injection sélective.

---

## 3. Délégation & choix du modèle par sous-agent

| Framework | Sous-agents ? | Choix du modèle par sous-agent ? | Comment le contexte passe |
|---|---|---|---|
| **smolagents** | oui (`managed_agents`) | **OUI — `model` par agent** | `task` (string) + `additional_args` (dict) |
| **OpenHands** | oui (delegate tool) | **NON par défaut** — `sub_agent_llm = parent_llm.model_copy()` ; ce qui varie = l'`agent_type` (prompt+outils) | `task` (string), **bloquant** |
| **Hermes** | non | — (mono-modèle) | — |
| **`agent.py`** | oui (`<run_agent>`) | **NON** — `Chat` hardcode `DEFAULT_MODEL` | **objets Python vivants** dans le namespace |
| **Claude Code** (réf.) | oui (Agent tool) | **OUI — `model: haiku/sonnet/opus`** | prompt de tâche |

### smolagents — modèle par agent (vérifié dans `agents.py`)
```python
class MultiStepAgent(ABC):
    def __init__(self, tools, model: Model, ..., max_steps: int = 20,
                 managed_agents: list | None = None, ...):
```
Chaque `managed_agent` est un agent complet avec **son propre `model`** → tu peux donner un modèle cheap aux workers et un modèle smart au manager. C'est exactement « lancer des sous-agents plus ou moins intelligents ».

Rendu dans le prompt (`code_agent.yaml`), les team members apparaissent comme des **fonctions Python** :
```
You can also give tasks to team members.
...Since this team member is a real human, be as detailed and verbose as necessary...
def {{ agent.name }}(task: str, additional_args: dict[str, Any]) -> str:
    """{{ agent.description }}"""
```

### OpenHands — varie l'agent_type, pas le modèle (vérifié dans `delegate/impl.py`)
```python
parent_llm = parent_conversation.agent.llm
sub_agent_llm = parent_llm.model_copy()       # <- même modèle que le parent
factory = get_agent_factory(name=agent_type)  # <- ce qui change = prompt+outils
worker_agent = factory.factory_func(sub_agent_llm)
```
Sa délégation est **bloquante** (`delegate_tool.j2`) : « *This is a blocking operation - waits for all sub-agents to complete* ».

### Le point fort unique de `agent.py`
La délégation passe des **objets Python vivants** (`namespace="http_get,htmldata"`) — la *vraie fonction* / variable, pas un string ni un dict. Et elle est **concurrente non-bloquante** (l'inverse d'OpenHands). Aucun des autres ne fait ça.

**Lacune `agent.py`** : pas de choix de modèle par sous-agent. `llm.py` fait `DEFAULT_MODEL = "deepseek/deepseek-v4-flash"` pour tous. Correctif simple : threader un `model=` depuis `run_agent` / `<run_agent model="...">` → `Agent` → `Chat`. Permettrait un coordinateur smart + des workers cheap.

---

## 4. Boucles « Ralph » (autonomie / itération)

**La Ralph Wiggum technique** (Geoffrey Huntley, mi-2025) : une simple boucle `while` qui relance un agent en mode YOLO sur un prompt « *work on the next task from todo.md* », avec :
- **contexte frais à chaque itération** (pas d'historique qui gonfle),
- **mémoire externe via fichiers** (`todo.md`, le repo lui-même),
- **assez de répétitions** pour qu'au final même Ralph y arrive,
- **feedback automatique** (tests, lint, scans) qui revient à l'agent.

Réf : [ghuntley.com/ralph](https://ghuntley.com/ralph/) · [how-to-ralph-wiggum](https://github.com/ghuntley/how-to-ralph-wiggum) · [HumanLayer: brief history of Ralph](https://www.humanlayer.dev/blog/brief-history-of-ralph)

### Qui a quoi

| Framework | Type de boucle | Ralph-like ? |
|---|---|---|
| **Ralph (canonique)** | wrapper shell externe, **contexte frais**, fichiers = mémoire | la référence |
| **Voyager** | boucle perpétuelle **intégrée** + automatic curriculum (propose sa propre prochaine tâche) + skill library = mémoire externe | **le plus proche en built-in**, mais garde sa mémoire (pas de reset) |
| **OpenHands** | loop multi-step interne (`max_iterations`) ; le *resolver* tourne une fois sur une issue | non (contexte persistant) |
| **smolagents** | loop `while step <= max_steps` (défaut 20) | non (contexte persistant) |
| **SWE-agent** | rollout unique jusqu'à `submit` | non |
| **`agent.py`** | loop interne `max_messages=200` + `compact_knowledge` (compaction, pas reset) | **entre les deux** |

**Constat clé** : Ralph est un **méta-pattern externe** autour de n'importe quel agent CLI ; ce n'est presque jamais *dans* le framework. Le seul built-in vraiment perpétuel est **l'automatic curriculum de Voyager**. Claude Code expose d'ailleurs un skill `/loop` qui implémente ce pattern.

### Où se situe `agent.py`
Sa boucle `_run_conversation` **garde le contexte et le compacte** (`compact_knowledge`) au lieu de repartir frais — c'est l'**anti-Ralph** : on optimise la continuité plutôt que le reset. Pour rendre `agent.py` Ralph-capable :
1. Boucle externe qui relance `create_agent()` à neuf à chaque tour (contexte frais).
2. `files/todo.md` (ou `state.json`) comme mémoire externe entre runs.
3. Feedback auto en fin de run (tests/lint) réinjecté dans le prompt suivant.
4. Critère d'arrêt (todo vide / tests verts) au lieu de `max_messages`.

> Note : le repo s'appelle `ralph/` — l'intention d'une boucle Ralph est probablement déjà là. Le design actuel (compaction + sous-agents concurrents + objets vivants) est plutôt un **« Ralph intelligent »** : au lieu de jeter le contexte, il le compacte et délègue le lourd.

---

## 5. Synthèse — forces de `agent.py` et emprunts utiles

### Déjà bien (validé par comparaison)
- **Outils = signatures Python live** (`inspect.signature` + docstring) : même philo que smolagents `to_code_prompt()`, plus léger que les schémas JSON.
- **System prompt sobre** (~1300 tok) vs 4263 (smolagents).
- **Délégation par objets vivants** : unique.
- **Délégation concurrente non-bloquante** + heartbeats `<agent_status>` : OpenHands est bloquant, les autres séquentiels.

### À emprunter (par ROI décroissant)
1. **Skill library façon Voyager** (les 2 prompts §2) : auto-décrire le code utile de `files/`, l'indexer, le réinjecter.
2. **Modèle par sous-agent** (façon smolagents / Claude Code) : `<run_agent model="...">` → coordinateur smart + workers cheap.
3. **Condenser structuré** (façon OpenHands `summarizing_prompt.j2`) : gabarit imposé `TASK / DONE / PENDING / STATE / next step` au lieu d'un `compact_knowledge` en texte libre.
4. **Mode Ralph optionnel** : wrapper externe à contexte frais + `todo.md` + feedback auto, pour les tâches longues autonomes.
5. **Doctrine SWE-agent** : petit prompt + outils excellents ; investir dans la *qualité des retours d'outils* (tracebacks curés) plutôt que dans plus de règles.

### Caveat sécurité (hors comparaison)
- `agent.py` fait `exec()` **en process**, sans sandbox (smolagents et OpenHands isolent via Docker/E2B).
- `llm.py:11` contient une **clé API OpenRouter en clair** → à révoquer et déplacer vers `.env` (`load_dotenv()` est déjà importé).
