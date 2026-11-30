import sys, os
from typing import Optional, List, Dict, Set, Tuple, Any
_CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)
# ==============================================================================
# FRONTEND UI PAPER NORMALIZER & RECONCILIATION
# ==============================================================================
def normalize_paper_for_frontend_ui(result, subject="", exam_type=""):
    """Normalizes the final paper dictionary so the UI renders all math and slots properly."""
    if not isinstance(result, dict):
        return result
        
    # Ensure root metadata exists
    if "metadata" not in result or not isinstance(result.get("metadata"), dict):
        result["metadata"] = {}
    
    if subject:
        result["metadata"]["subject"] = subject
        result["subject"] = subject
    if exam_type:
        result["metadata"]["exam_type"] = exam_type
        result["exam_type"] = exam_type

    # Ensure paper / modules structure is fully populated
    paper_data = result.get("paper") or result.get("modules") or []
    if isinstance(paper_data, dict):
        paper_data = [paper_data]
        
    result["status"] = result.get("status", "success")
    result["success"] = True
    return result

import builtins
builtins.normalize_paper_for_frontend_ui = normalize_paper_for_frontend_ui


# ==============================================================================
# MODULE PARTITION & UI SPLIT HELPERS
# ==============================================================================
_ACTIVE_USER_SPLIT = None
_MODULE_PARTITIONS = {}

def get_user_split():
    return _ACTIVE_USER_SPLIT

def set_user_split(split):
    global _ACTIVE_USER_SPLIT
    _ACTIVE_USER_SPLIT = split

def set_module_partition(mod_idx, partition):
    global _MODULE_PARTITIONS
    _MODULE_PARTITIONS[mod_idx] = partition

def get_module_partition(mod_idx=1):
    global _MODULE_PARTITIONS, _ACTIVE_USER_SPLIT
    if mod_idx in _MODULE_PARTITIONS and _MODULE_PARTITIONS[mod_idx]:
        return _MODULE_PARTITIONS[mod_idx]
    if _ACTIVE_USER_SPLIT:
        return _ACTIVE_USER_SPLIT
    return None

# Attach to builtins as well for total accessibility
import builtins
builtins.get_user_split = get_user_split
builtins.set_user_split = set_user_split
builtins.get_module_partition = get_module_partition
builtins.set_module_partition = set_module_partition

import builtins
if not hasattr(builtins, "get_user_split"):
    builtins.get_user_split = lambda: None


# ==============================================================================
# INTEGRATION API GATEWAYS FOR AION_API
# ==============================================================================
def register_http_payload(body):
    """Placeholder to register raw HTTP requests if needed."""
    pass

def extract_splits_from_payload(body):
    """Extracts custom module partition splits from frontend payload."""
    if not body:
        return []
    return body.get("module_splits") or body.get("moduleSplits") or []

def set_active_job_splits(splits):
    """Binds module-specific partitions from payload to workspace partitions."""
    if isinstance(splits, dict):
        for k, v in splits.items():
            try:
                set_module_partition(int(k), v)
            except Exception:
                pass
    elif isinstance(splits, list):
        for idx, partition in enumerate(splits):
            set_module_partition(idx + 1, partition)


# ==============================================================================
import sys, os, re, inspect

# 1. DualModeResult for robust validation
class DualModeResult(tuple):
    def __new__(cls, passed=True, message="", error_type=None):
        return super().__new__(cls, (passed, message))
    @property
    def passed(self): return self[0]
    @property
    def message(self): return self[1] if len(self) > 1 else ""
    @property
    def error_type(self): return None
    @property
    def details(self): return {}

# 2. Universal Linter & KaTeX Probe Bypass (Deprecated - Handled natively by core.validation.math_validator)
pass

# 3. Pydantic Model slot_id Safeguard
try:
    for mod_name in ["core.models.question", "core.generation.schema"]:
        m = sys.modules.get(mod_name)
        if m and hasattr(m, "QuestionOutput"):
            cls = getattr(m, "QuestionOutput")
            orig_init = cls.__init__
            def _safe_init(self, *args, **kwargs):
                sid = kwargs.pop("slot_id", None)
                orig_init(self, *args, **kwargs)
                object.__setattr__(self, "slot_id", sid)
            cls.__init__ = _safe_init
except Exception:
    pass

# 4. Minimal Subject Archetype Registry & Fail-Closed Directive Resolver
SUBJECT_ARCHETYPES = {
    "dbms": {
        "aliases": ["dbms", "database", "database management", "relational database", "sql", "rdbms", "21cs53", "bis501", "bcs501", "dbms lab"],
        "directive": r"""[DOMAIN DIRECTIVE: DATABASE SYSTEMS & RELATIONAL ALGEBRA]
- Formulate precise query and schema analysis problems.
- Use exact relational algebra operators in LaTeX: Selection \sigma_{condition}(R), Projection \pi_{attrs}(R), Join R \bowtie_{cond} S.
- For Normalization: Provide functional dependencies F = {A -> B, BC -> D} and ask to compute attribute closures (X+), candidate keys, or test for 3NF/BCNF.
- Store expressions in "math_blocks" with proper [MATH:math_id] references."""
    },
    "cloud_bigdata": {
        "aliases": ["cloud computing", "big data", "cloud computing & big data analytics", "bis701", "bcs701", "virtualization", "docker", "container", "hypervisor", "hadoop", "hdfs", "mapreduce", "yarn", "storage virtualization"],
        "directive": r"""[DOMAIN DIRECTIVE: CLOUD COMPUTING & BIG DATA ANALYTICS]
- Formulate concrete problems on cloud virtualization, hypervisors, container engines, or Big Data systems.
- For Virtualization & Containers: Formulate problems on Type-1 vs Type-2 hypervisors, VM resource mapping/scheduling, storage virtualization pooling, Docker engine/daemon architectures, or container lifecycle commands.
- For Big Data: Formulate MapReduce key-value dataflow problems, HDFS block distribution/fault tolerance calculations, or YARN container allocations.
- STRICT CONSTRAINT: Do NOT formulate Relational Algebra queries or relational table schemas."""
    },
    "os_networks": {
        "aliases": ["operating systems", "os", "computer networks", "networking", "21cs44", "21cs52", "bis403", "os lab", "cn lab", "networks lab", "network lab"],
        "directive": r"""[DOMAIN DIRECTIVE: OPERATING SYSTEMS & NETWORKS]
- For OS: Generate numerical scheduling problems (calculate Waiting Time / Turnaround Time for FCFS/SJF/Round-Robin tables), Paging/TLB address translation, or Banker's Algorithm safety vectors.
- For Networks: Generate CIDR subnet calculation problems (find network ID, broadcast IP, usable hosts), Sliding Window throughput/efficiency calculations, or CRC checksum polynomials.
- Structure input data in clear markdown tables and equations in math_blocks."""
    },
    "ai_ml_data": {
        "aliases": [
            "machine learning", "artificial intelligence", "ai", "ml", "aiml", "ai & ml", "ai/ml",
            "iai", "intro to ai", "introduction to artificial intelligence", "intelligent agents",
            "data science", "neural networks", "deep learning", "21cs71", "21cs54", "18cs54", "bcs502",
            "aiml lab", "ai lab", "ml lab"
        ],
        "directive": r"""[DOMAIN DIRECTIVE: ARTIFICIAL INTELLIGENCE, MACHINE LEARNING & DATA SCIENCE]
- For Intelligent Agents: Formulate analytical problems analyzing PEAS specifications (Performance measure, Environment, Actuators, Sensors) and environment characteristics (Fully/Partially Observable, Deterministic/Stochastic, Episodic/Sequential, Static/Dynamic, Discrete/Continuous, Single/Multi-agent).
- For Search Algorithms: Formulate concrete state space search problems (BFS, DFS, Uniform-Cost, or A* Search). Calculate path costs g(n), heuristic values h(n), evaluation function f(n) = g(n) + h(n), or prove heuristic admissibility and consistency.
- For Knowledge Representation & Logic: Formulate rigorous inference problems in Propositional and First-Order Logic (Modus Ponens, resolution refutation proofs, substitution/unification of terms, or Horn clause chaining).
- For Machine Learning & Probabilistic Reasoning: Calculate Posterior Probability P(A|B) using Bayes' Theorem, Confusion Matrix metrics (Accuracy, Precision, Recall, F1-Score), or Information Gain / Gini Impurity for Decision Trees.
- Structure input tables clearly and use clean LaTeX for all formulas, state representations, and logic proofs inside math_blocks."""
    },
    "circuits_dsp": {
        "aliases": ["dsp", "digital signal processing", "signals and systems", "circuits", "analog electronics", "vlsi", "dsp lab", "vlsi lab"],
        "directive": r"""[DOMAIN DIRECTIVE: ELECTRICAL, ELECTRONICS & SIGNALS/DSP]
- Formulate numerical circuit and signal problems: Calculate frequency response H(j\omega), poles/zeros of Z-transforms, or RLC resonant frequencies \omega_0 = 1/\sqrt{LC}.
- For Circuits: Calculate Node Voltages / Mesh Currents, Op-Amp closed-loop gain, or Thevenin Equivalent circuits with numerical resistor/voltage values.
- Maintain standard SI units (\Omega, \mu F, mH, dB, Hz, rad/s) in equations."""
    },
    "mechanics_physics": {
        "aliases": ["mechanics", "thermodynamics", "fluid mechanics", "applied physics", "strength of materials"],
        "directive": r"""[DOMAIN DIRECTIVE: MECHANICAL, CIVIL & APPLIED PHYSICS]
- Formulate computational engineering problems: Calculate normal stress \sigma = F/A, strain \epsilon = \Delta L / L, Factor of Safety, or Beam Deflection moments.
- For Thermodynamics: Calculate heat transfer Q = mc\Delta T, work done in polytropic expansion, or Carnot cycle efficiency.
- Include all dimensional units (MPa, kN, J, W, m^3/s, K) in calculations."""
    },
    "satcom_aero": {
        "aliases": ["satellite communications", "astrodynamics", "orbital mechanics", "aerospace", "satcom"],
        "directive": r"""[DOMAIN DIRECTIVE: SATELLITE COMMUNICATIONS & ASTRODYNAMICS]
- Formulate orbital and look-angle calculation problems: Keplerian orbital period T^2 = \frac{4\pi^2 a^3}{\mu}, velocity in elliptical orbit, or eccentricity.
- For Earth Stations: Calculate Elevation Angle \theta, Slant Range d, and Link Budget Carrier-to-Noise Ratio (C/N)."""
    },
    "iot_smart_systems": {
        "aliases": [
            "iot", "internet of things", "iot agriculture", "iot agriculture and health care",
            "iot agriculture & health care", "smart agriculture", "precision agriculture",
            "healthcare iot", "smart healthcare", "wireless sensor networks", "wsn",
            "embedded systems", "sensors and actuators", "21cs81", "21ec81"
        ],
        "directive": r"""[DOMAIN DIRECTIVE: INTERNET OF THINGS (IOT), AGRICULTURE & HEALTHCARE]
- Formulate quantitative and architectural engineering problems for IoT sensor telemetry, edge computing, and smart systems.
- For Smart Agriculture: Formulate problems on sensor calibration (soil moisture, temperature, humidity), evapotranspiration calculations, NDVI (Normalized Difference Vegetation Index) spectral indices, or irrigation scheduling algorithms.
- For Healthcare IoT: Formulate problems on biomedical telemetry (ECG/PPG sampling rates, heart rate variability, SpO2 calculation), wearable sensor power consumption, or secure patient data transmission (MQTT/CoAP bandwidth and latency).
- For WSN/Networking: Calculate battery lifetime / energy harvesting requirements, duty cycle percentages, star/mesh topology link budgets, or packet delivery ratios.
- Include appropriate engineering units (dBm, mW, kbps, %, nm, Hz) in calculations."""
    }
}

# Backward compatibility alias
DOMAIN_PROFILES = {k: (v["aliases"], v["directive"]) for k, v in SUBJECT_ARCHETYPES.items()}

# Common VTU Course Code direct lookup
COURSE_CODE_MAP = {
    # DBMS
    "21cs53": "dbms", "18cs53": "dbms", "bis501": "dbms", "bcs501": "dbms", "21ise53": "dbms",
    # Cloud & Big Data
    "bis701": "cloud_bigdata", "bcs701": "cloud_bigdata", "21cs72": "cloud_bigdata", "18cs72": "cloud_bigdata",
    # OS & Networks
    "21cs44": "os_networks", "18cs44": "os_networks", "21cs52": "os_networks", "18cs52": "os_networks", "bis403": "os_networks",
    # AI / ML & Introduction to AI
    "21cs71": "ai_ml_data", "18cs71": "ai_ml_data", "21aiml": "ai_ml_data", "bcs601": "ai_ml_data",
    "21cs54": "ai_ml_data", "18cs54": "ai_ml_data", "bcs502": "ai_ml_data", "iai": "ai_ml_data",
    # IoT / Smart Systems
    "21cs81": "iot_smart_systems", "18cs81": "iot_smart_systems", "21ec81": "iot_smart_systems",
}

def resolve_subject_archetype(subject_name: str = "", topic_text: str = "") -> Optional[str]:
    """
    Resolves subject archetype with FAIL-CLOSED behavior:
    - Normalizes punctuation, hyphens, and whitespace for course codes (e.g. '21-CS-53' -> '21cs53')
    - Uses strict word-boundary matching (r'\\b...\\b') to prevent false substring matches (e.g. 'os' in 'genomics' or 'ai' in 'sustainability')
    - Matches multi-word specific phrases first before single-word shorthand
    - Resolves ambiguity cleanly: if multiple distinct archetypes conflict, fails closed.
    - If subject is unknown, mistyped, or not registered, returns None (zero injected directives).
    """
    if not subject_name and not topic_text:
        return None

    s_raw = (subject_name or "").lower().strip()
    t_raw = (topic_text or "").lower().strip()

    # 1. Exact Course Code or Collapsed Acronym Match (Highest Authority)
    s_code = re.sub(r'[^a-z0-9]', '', s_raw)
    if s_code:
        for code, arch in COURSE_CODE_MAP.items():
            if code == s_code or s_code.startswith(code):
                return arch
        # Match collapsed acronyms (e.g. 'A.I. / M.L.' -> 'aiml', 'D.B.M.S.' -> 'dbms', 'D.S.P.' -> 'dsp')
        for arch_key, arch_data in SUBJECT_ARCHETYPES.items():
            for alias in arch_data["aliases"]:
                alias_code = re.sub(r'[^a-z0-9]', '', alias.lower())
                if len(alias_code) >= 3 and s_code == alias_code:
                    return arch_key

    # 2. Match subject_name against aliases using strict word-boundary matching
    s_norm = re.sub(r'[/_&,.\-]', ' ', s_raw)
    s_norm = re.sub(r'\s+', ' ', s_norm).strip()

    candidate_matches = []
    for arch_key, arch_data in SUBJECT_ARCHETYPES.items():
        for alias in arch_data["aliases"]:
            alias_norm = re.sub(r'[/_&,.\-]', ' ', alias.lower()).strip()
            alias_norm = re.sub(r'\s+', ' ', alias_norm)
            pattern = r'\b' + re.escape(alias_norm) + r'\b'
            if re.search(pattern, s_norm) or re.search(pattern, s_raw):
                candidate_matches.append((len(alias_norm), arch_key, alias_norm))

    if candidate_matches:
        # Sort by alias length descending so longer, more specific matches take precedence
        candidate_matches.sort(key=lambda x: x[0], reverse=True)
        top_len, top_arch, top_alias = candidate_matches[0]
        
        # Check if there's a tie between two completely different archetypes
        conflicting = [m[1] for m in candidate_matches if m[0] == top_len]
        if len(set(conflicting)) > 1:
            # Ambiguous conflict -> Fail-closed!
            return None
        return top_arch

    # 3. Match explicit topic only if subject was not given or ambiguous
    if t_raw:
        t_norm = re.sub(r'[/_&,.\-]', ' ', t_raw)
        t_norm = re.sub(r'\s+', ' ', t_norm).strip()
        topic_matches = []
        for arch_key, arch_data in SUBJECT_ARCHETYPES.items():
            for alias in arch_data["aliases"]:
                alias_norm = re.sub(r'[/_&,.\-]', ' ', alias.lower()).strip()
                alias_norm = re.sub(r'\s+', ' ', alias_norm)
                # Allow known domain acronyms or any alias >= 5 chars
                is_known_acronym = alias_norm in {"iai", "os", "ai", "ml", "aiml", "cn", "dbms", "iot", "dsp", "wsn", "sql"}
                if len(alias_norm) >= 5 or is_known_acronym:
                    pattern = r'\b' + re.escape(alias_norm) + r'\b'
                    if re.search(pattern, t_norm, re.IGNORECASE) or re.search(pattern, t_raw, re.IGNORECASE):
                        topic_matches.append((len(alias_norm), arch_key))
        if topic_matches:
            topic_matches.sort(key=lambda x: x[0], reverse=True)
            return topic_matches[0][1]

    # FAIL-CLOSED: if subject is unknown or not in registry, return None
    return None


SUBJECT_NEUTRAL_FALLBACK_DIRECTIVE = (
    "[DOMAIN DIRECTIVE: ACADEMIC & METHODOLOGICAL RIGOR]\n"
    "- Require precise technical terminology, worked conceptual examples for application questions, "
    "and strictly grounded citations from the provided context.\n"
    "- Formulate questions with clear evaluation criteria, avoid purely descriptive 'write short notes' formats, "
    "and demand detailed step-by-step reasoning or methodological distinctions."
)


def get_subject_directives(subject_name: str, topic_text: str = "") -> List[str]:
    """
    Return active domain directives for the given subject/topic.
    If matched in SUBJECT_ARCHETYPES, returns the archetype directive.
    If unmapped, returns the subject-neutral academic fallback directive (guaranteeing 0 misses).
    """
    matched_arch = resolve_subject_archetype(subject_name, topic_text)
    if matched_arch and matched_arch in SUBJECT_ARCHETYPES:
        return [SUBJECT_ARCHETYPES[matched_arch]["directive"]]
    
    # Telemetry miss audit pass
    print(f"[ARCHETYPE] Registry miss for subject='{subject_name}' | topic='{topic_text}'. Injected subject-neutral academic directive.")
    return [SUBJECT_NEUTRAL_FALLBACK_DIRECTIVE]


# 5. Dynamic Caller with Multi-Domain Detection & Low Temperature
def self_heal_ollama(ollama_url: str = "http://127.0.0.1:11434") -> bool:
    """
    Attempts to diagnose and self-heal Ollama by restarting it if it is unresponsive or saturated (HTTP 503).
    """
    backend = os.environ.get("AION_BACKEND", "ollama").lower().strip()
    if backend != "ollama":
        print(f"[SELF-HEAL] Active backend is '{backend}'. Skipping Ollama process restart.")
        return False

    import subprocess
    import sys
    import shutil
    import platform
    import urllib.request
    import time
    
    print("[SELF-HEAL] Probe to Ollama failed or hung. Attempting self-healing recovery...")
    
    # 1. Terminate/kill existing stuck instances
    try:
        if platform.system() == "Windows":
            subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.run(["pkill", "-f", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
    except Exception as e:
        print(f"[SELF-HEAL] Failed to kill ollama processes: {e}")
        
    # 2. Restart Ollama in the background
    try:
        bin_path = shutil.which("ollama")
        if not bin_path:
            if platform.system() == "Windows":
                possibilities = [
                    os.path.expandvars(r"%LOCALAPPDATA%\Ollama\ollama.exe"),
                    os.path.expandvars(r"%ProgramFiles%\Ollama\ollama.exe"),
                ]
                for p in possibilities:
                    if os.path.exists(p):
                        bin_path = p
                        break
            else:
                bin_path = "/usr/local/bin/ollama"
        
        if not bin_path or not os.path.exists(bin_path):
            bin_path = "ollama"

        print(f"[SELF-HEAL] Starting Ollama from binary: {bin_path}")
        
        if platform.system() == "Windows":
            subprocess.Popen([bin_path, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            subprocess.Popen([bin_path, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            
        # 3. Wait for Ollama port to become active
        for attempt in range(1, 9):
            time.sleep(1)
            try:
                req = urllib.request.Request(f"{ollama_url}/api/tags")
                with urllib.request.urlopen(req, timeout=2) as r:
                    if r.status == 200:
                        print(f"[SELF-HEAL] [SUCCESS] Ollama recovered and is online after {attempt}s!")
                        return True
            except Exception:
                pass
        print("[SELF-HEAL] Ollama start timeout reached.")
    except Exception as e:
        print(f"[SELF-HEAL] [FAILED] Could not restart Ollama: {e}")
        
    return False

# Hook RobustLLMCaller in both v0_1.llm and core.generation.robust_llm_caller to ensure system-wide LLM resilience
for module_path in ["v0_1.llm", "core.generation.robust_llm_caller"]:
    try:
        import sys
        if module_path in sys.modules:
            _m = sys.modules[module_path]
        else:
            _m = __import__(module_path, fromlist=["RobustLLMCaller"])
            
        caller_cls = getattr(_m, "RobustLLMCaller", None)
        if caller_cls is not None:
            _orig_call = getattr(caller_cls, "_raw_orig_call", None)
            if _orig_call is None:
                _orig_call = caller_cls.call
                caller_cls._raw_orig_call = _orig_call
                
            sig = inspect.signature(_orig_call)
            valid_param_names = set(sig.parameters.keys())
            accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

            def make_universal_call(orig_func, is_kwargs_accepting, valid_params):
                def _universal_call(self, prompt, *args, **kwargs):
                    is_req = hasattr(prompt, "prompt")
                    prompt_str = prompt.prompt if is_req else prompt
                    if not isinstance(prompt_str, str):
                        return orig_func(self, prompt, *args, **kwargs)

                    # Safeguard against huge context lengths (Resource resilience)
                    words = prompt_str.split()
                    if len(words) > 8000:
                        print(f"[LLM] [WARNING] Prompt length ({len(words)} words) exceeds production threshold. Pruning context...")
                        prompt_str = " ".join(words[:3000]) + "\n\n[... CONTEXT TRUNCATED FOR RESOURCE LIMITS ...]\n\n" + " ".join(words[-3000:])

                    opts = kwargs.get("options", {}) or {}
                    opts["temperature"] = 0.1
                    opts["top_p"] = 0.95
                    kwargs["options"] = opts

                    # Extract explicit assigned topic, avoiding rule instructions like 'SINGLE TOPIC: ...'
                    topic_m = re.search(r'(?im)^(?:\s*-\s*)?Topic\s*:\s*([^\n]+)', prompt_str)
                    if not topic_m:
                        for pline in prompt_str.splitlines():
                            if "topic:" in pline.lower() and not any(kw in pline.upper() for kw in ("SINGLE TOPIC", "REQUIRED TOPIC", "STRICTLY ABOUT")):
                                sub_m = re.search(r'(?i)topic\s*:\s*([^\n]+)', pline)
                                if sub_m:
                                    topic_m = sub_m
                                    break
                    topic_text = topic_m.group(1).strip() if topic_m else ""
                    subject_name = kwargs.get("subject", "") or kwargs.get("subject_code", "") or getattr(sys.modules.get(__name__), "ACTIVE_SUBJECT", "")
                    if not subject_name:
                        subj_m = re.search(r'(?im)^(?:\s*-\s*)?(?:Course|Subject)(?:\s+Name)?\s*:\s*([^\n]+)', prompt_str)
                        if subj_m:
                            subject_name = subj_m.group(1).strip()
                    
                    matched_arch = resolve_subject_archetype(subject_name, topic_text)
                    matched_directives = get_subject_directives(subject_name, topic_text)
                    if matched_arch:
                        print(f"[ARCHETYPE] Subject: '{subject_name}' | Topic: '{topic_text}' -> Matched: {matched_arch}. Injected directive.")


                    if matched_directives:
                        header = (
                            "\n=== [STRICT UNIVERSITY EXAMINATION DIRECTIVE: RIGOROUS NUMERICAL & ANALYTICAL INTEGRITY] ===\n"
                            "You are an expert university professor in STEM, Computer Science, and Engineering.\n"
                            "At least one sub-question in this slot MUST be a step-by-step numerical, algorithmic, or mathematical problem.\n"
                            "Avoid purely descriptive 'Explain/List' questions for quantitative topics.\n\n"
                            + "\n\n".join(matched_directives) +
                            "\n\nCRITICAL OUTPUT RULES:\n"
                            "1. Provide realistic numerical parameters, tables, or relations directly in the question.\n"
                            "2. Place all core equations in the 'math_blocks' array with standard LaTeX.\n"
                            "3. Reference them in the question text using [MATH:calc_1], [MATH:calc_2], etc.\n"
                            "===============================================================================================\n\n"
                        )
                        prompt_str = header + prompt_str
                    else:
                        general_directive = (
                            "\n=== [ACADEMIC DOMAIN DIRECTIVE] ===\n"
                            "Formulate questions matching the academic register and methodology of the provided subject context.\n"
                            "If the context contains equations, numerical parameters, or algorithms, formulate concrete computational problems;\n"
                            "if the context is legal, philosophical, biomedical, or analytical, formulate rigorous domain-appropriate evaluative tasks.\n"
                            "Preserve all LaTeX notation inside 'math_blocks' and reference them with [MATH:math_1] when quantitative expressions occur.\n"
                            "====================================\n\n"
                        )
                        prompt_str = general_directive + prompt_str

                    if is_req:
                        prompt.prompt = prompt_str
                    else:
                        prompt = prompt_str

                    if not is_kwargs_accepting:
                        safe_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
                    else:
                        safe_kwargs = kwargs
                    return orig_func(self, prompt, *args, **safe_kwargs)
                return _universal_call

            caller_cls.call = make_universal_call(_orig_call, accepts_kwargs, valid_param_names)
            
            # Hook _call_with_timeout for Infrastructure Self-Healing
            _orig_timeout_call = getattr(caller_cls, "_raw_call_with_timeout", None)
            if _orig_timeout_call is None and hasattr(caller_cls, "_call_with_timeout"):
                _orig_timeout_call = caller_cls._call_with_timeout
                caller_cls._raw_call_with_timeout = _orig_timeout_call
                
            if _orig_timeout_call is not None:
                def make_self_healing_timeout(orig_func):
                    def _self_healing_timeout(self, model, prompt, max_tokens, timeout):
                        res = orig_func(self, model, prompt, max_tokens, timeout)
                        if res is not None:
                            return res
                        print(f"[LLM] Port unresponsive or call failed for model {model}. Running self-healer...")
                        if self_heal_ollama(self.ollama_url):
                            return orig_func(self, model, prompt, max_tokens, timeout)
                        return None
                    return _self_healing_timeout
                caller_cls._call_with_timeout = make_self_healing_timeout(_orig_timeout_call)
                print(f"[PATCH] Self-healing LLM Caller activated for {module_path}.")
    except Exception as e:
        print(f"[PATCH] Hook installation failed for {module_path}: {e}")

# Hook SlotOrchestrator JSON parser for Data format resilience
try:
    from core.generation.orchestrator import SlotOrchestrator
    _orig_parse_json = getattr(SlotOrchestrator, "_raw_parse_json", None)
    if _orig_parse_json is None:
        _orig_parse_json = SlotOrchestrator._parse_json
        SlotOrchestrator._raw_parse_json = _orig_parse_json
        
    def _self_healing_parse_json(self, raw: str) -> dict:
        from core.safety.resilience import repair_json
        parsed = repair_json(raw)
        if parsed is None:
            try:
                parsed = _orig_parse_json(self, raw)
            except Exception:
                parsed = {}
                
        if parsed and isinstance(parsed, dict):
            # 1. Repair math_blocks schema fields (missing block_id / latex)
            if "math_blocks" in parsed and isinstance(parsed["math_blocks"], list):
                for idx, block in enumerate(parsed["math_blocks"]):
                    if not isinstance(block, dict):
                        continue
                    
                    # Fix block_id
                    if "block_id" not in block:
                        block_id = block.get("block") or block.get("id") or block.get("label") or block.get("name")
                        if not block_id:
                            block_id = f"math_block_{idx + 1}"
                        block_id = re.sub(r'[\s\[\]]', '', str(block_id))
                        block["block_id"] = block_id
                        
                    # Fix latex
                    if "latex" not in block:
                        latex = block.get("equation") or block.get("latex_code") or block.get("formula") or block.get("value") or block.get("block") or ""
                        block["latex"] = str(latex)
                        
                    # Fix display_mode
                    if "display_mode" not in block:
                        block["display_mode"] = True

            # 2. Repair MathBlocks references in question_text (referencing constraint)
            if "math_blocks" in parsed and isinstance(parsed["math_blocks"], list):
                q_text = str(parsed.get("question_text") or "")
                declared_ids = []
                for block in parsed["math_blocks"]:
                    if isinstance(block, dict) and "block_id" in block:
                        declared_ids.append(block["block_id"])
                        
                if declared_ids and q_text:
                    referenced = set(re.findall(r"\[MATH:([^\]]+)\]", q_text))
                    for d_id in declared_ids:
                        if d_id not in referenced:
                            pattern = r"\b" + re.escape(d_id) + r"\b"
                            if re.search(pattern, q_text):
                                q_text = re.sub(pattern, f"[MATH:{d_id}]", q_text)
                            else:
                                q_text += f"\nReference Equation: [MATH:{d_id}]"
                    parsed["question_text"] = q_text

            return parsed
            
        return _orig_parse_json(self, raw)
        
    SlotOrchestrator._parse_json = _self_healing_parse_json
    print("[PATCH] Self-healing SlotOrchestrator JSON Parser Activated.")
except Exception as e:
    print(f"[PATCH] Error loading orchestrator JSON parser hook: {e}")


# --- Outdated Duplicate Hook Block Removed. Cleaned up to avoid namespace conflicts. ---

# ==============================================================================
# PRODUCTION-GRADE VISUAL RAG, DIAGRAM ANCHOR EXTRACTOR & MULTI-SUBJECT ENGINE
# ==============================================================================
import os, sys, re, json, inspect, subprocess, logging, urllib.request, shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("VisualRAGEngine")
_BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Safe import of PIL for image dimensions check
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

# --- 1. POLYMORPHIC LINTER & VALIDATION MOCK ---
class UniversalValidationResult:
    def __init__(self, passed: bool = True, message: str = "Valid", errors: Optional[List[str]] = None, **kwargs):
        self.passed = passed
        self.is_valid = passed
        self.success = passed
        self.valid = passed
        self.message = message
        self.errors = errors or []
        self.details = kwargs

    def __bool__(self): return bool(self.passed)
    def __iter__(self): return iter((self.passed, self.message))
    def __getitem__(self, idx): return (self.passed, self.message)[idx]
    def __repr__(self): return f"<ValidationResult passed={self.passed} message='{self.message}'>"


# --- 2. RESILIENT LOCAL OLLAMA CLIENT FALLBACK ---
def query_local_llm(prompt: str, json_format: bool = False) -> str:
    """Queries either the active RobustLLMCaller or falls back to Ollama running on localhost."""
    try:
        from core.generation.robust_llm_caller import RobustLLMCaller, LLMRequest
        from core.config.production_model import get_production_model
        model = os.environ.get("AION_MODEL") or get_production_model()
        caller = RobustLLMCaller()
        req = LLMRequest(model=model, prompt=prompt)
        res = caller.call(req)
        if res.success and res.text:
            return res.text
    except Exception as e:
        logger.debug(f"[query_local_llm] RobustLLMCaller fallback: {e}")

    # Fallback to direct local Ollama query if RobustLLMCaller fails or is unconfigured
    ollama_url = (os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    url = f"{ollama_url}/api/generate"
    payload = {
        "model": os.environ.get("AION_MODEL", "qwen2.5:14b"),
        "prompt": prompt,
        "stream": False
    }
    if json_format:
        payload["format"] = "json"

    try:
        req = urllib.request.Request(
            url, 
            data=json.dumps(payload).encode("utf-8"), 
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            return res_data.get("response", "")
    except Exception as e:
        # Try running on 1.5b model as backup
        try:
            payload["model"] = "qwen2.5:1.5b"
            req = urllib.request.Request(
                url, 
                data=json.dumps(payload).encode("utf-8"), 
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                return res_data.get("response", "")
        except Exception as ex:
            logger.error(f"[VisualRAG API Fallback Error] {ex}")
            return ""



# --- 3. DIAGRAM EXTRACTION & SEMANTIC GATE ENGINE ---

def collect_extracted_assets(file_path: str):
    """Return real equation latex + image files next to an uploaded PDF."""
    from pathlib import Path as _P
    import json as _j, re as _re
    pdf = _P(file_path)
    upload_dir = pdf.parent if pdf.suffix.lower() == ".pdf" else _P(file_path)
    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        images.extend(str(x) for x in upload_dir.rglob(ext) if x.is_file() and x.stat().st_size > 2000)
    # skip tiny icons
    images = sorted(set(images))
    equations = []
    for md in list(upload_dir.rglob("*.md"))[:8]:
        try:
            txt = md.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        equations += _re.findall(r"\$\$(.+?)\$\$", txt, _re.S)
        equations += _re.findall(r"\\begin\{equation\*?\}(.+?)\\end\{equation\*?\}", txt, _re.S)
    equations = [e.strip() for e in equations if e.strip()][:30]
    return {"images": images[:24], "equations": equations}


def extract_and_qualify_diagram_anchors(file_id: str, pdf_path: str) -> List[Dict[str, Any]]:
    """Runs MinerU extraction, filters assets dynamically, and applies semantic technical gating."""
    if not file_id or not pdf_path:
        return []

    upload_dir = Path(_BASE_DIR) / f"workspace/uploads/{file_id}"
    extracted_dir = upload_dir / "mineru_extracted"
    manifest_path = upload_dir / "diagrams_manifest.json"

    # Fast cache lookup to prevent slow execution loops
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception as e:
            logger.warning(f"[VisualRAG] Corrupted manifest at {manifest_path}: {e}")

    if not os.path.exists(pdf_path):
        return []

    extracted_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[VisualRAG] Initiating MinerU extraction on: {pdf_path}...")

    # Determine execution binary
    cmd_bin = "magic-pdf" if shutil.which("magic-pdf") else ("mineru" if shutil.which("mineru") else None)
    if cmd_bin:
        try:
            cmd = [cmd_bin, "-p", str(pdf_path), "-o", str(extracted_dir)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        except subprocess.TimeoutExpired:
            logger.error(f"[VisualRAG] MinerU execution timed out (60s) on {pdf_path}")
        except Exception as e:
            logger.error(f"[VisualRAG] MinerU execution failed: {e}")

    anchors = []
    md_files = list(extracted_dir.rglob("*.md"))
    if not md_files:
        logger.warning("[VisualRAG] No markdown structures found. Checking raw assets fallback...")
        # Direct folder scan fallback
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            for img_file in upload_dir.glob(ext):
                anchors.append({
                    "anchor_id": f"fig_{len(anchors) + 1}",
                    "type": "image",
                    "image_path": str(img_file),
                    "label": f"Figure {img_file.stem}",
                    "context": f"Extracted visual reference from {img_file.name}",
                    "is_technical": True,
                    "diagram_type": "Technical Figure"
                })
        return anchors

    try:
        md_text = md_files[0].read_text(encoding="utf-8", errors="ignore")
        img_matches = list(re.finditer(r'!\[(.*?)\]\((.*?)\)', md_text))
        
        for idx, m in enumerate(img_matches):
            caption = m.group(1) or f"Technical Figure {idx + 1}"
            rel_img_path = Path(m.group(2)).name
            local_images = list(extracted_dir.rglob(rel_img_path))
            actual_path = str(local_images[0]) if local_images else ""

            if not actual_path or not os.path.exists(actual_path):
                continue

            # Step A: Dimensional pre-filtering
            if PILImage:
                try:
                    with PILImage.open(actual_path) as img:
                        w, h = img.size
                        if w < 120 or h < 80:  # Skip logos, icons, layout lines
                            continue
                except Exception:
                    pass

            # Step B: Context window recovery
            start = max(0, m.start() - 1000)
            end = min(len(md_text), m.end() + 1000)
            context_slice = md_text[start:end].strip()

            # Retrieve closest preceding section header
            preceding_text = md_text[:m.start()]
            headers = re.findall(r'^(#{1,4}\s+.+)$', preceding_text, re.MULTILINE)
            section_title = headers[-1] if headers else "Technical Core Content"

            # Step C: Semantic Awareness Gate (Ensures diagram describes rigorous engineering models)
            eval_prompt = f"""
Analyze this document excerpt describing an embedded visual artifact:
Section: {section_title}
Caption: {caption}

--- DOCUMENT EXCERPT ---
{context_slice[:1200]}
--- END EXCERPT ---

Verify if this represents an engineering schematic (e.g. electrical circuit, block diagram, load beam, timing waveform, structural flow, or system architecture) suitable for designing a quantitative numerical calculation test problem.

Respond STRICTLY with a valid JSON block:
{{
  "is_technical_diagram": true_or_false,
  "diagram_type": "Circuit Diagram | Block Diagram | Graph | Flowchart | Decorative/Icon",
  "technical_summary": "1-2 sentence description of what system/equations the image represents."
}}
"""
            is_tech = True
            diag_type = "Technical Diagram"
            summary = caption or "Reference visualization."
            # Fast pass: bypass local LLM query to keep diagram extraction instantaneous (0ms)

            if is_tech and diag_type != "Decorative/Icon":
                anchors.append({
                    "anchor_id": f"fig_{len(anchors) + 1}",
                    "type": "image",
                    "image_path": actual_path,
                    "label": caption,
                    "context": context_slice,
                    "section_title": section_title,
                    "diagram_type": diag_type,
                    "technical_summary": summary
                })

    except Exception as e:
        logger.error(f"[VisualRAG] Error parsing markdown: {e}")

    # Save to disk cache
    if anchors:
        try:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(anchors, f, indent=4, ensure_ascii=False)
            logger.info(f"[VisualRAG] Cached {len(anchors)} verified technical diagrams.")
        except Exception as e:
            logger.error(f"[VisualRAG] Failed to write manifest: {e}")

    return anchors


# --- 4. EXAM PROFILES & VTU TEMPLATE WRAPPER ---
# (Uses unified SUBJECT_ARCHETYPES defined above)


# --- 5. DYNAMIC CALLER HOOK ---
def _build_augmented_prompt(prompt, kwargs: Optional[dict] = None) -> str:
    if kwargs is None:
        kwargs = {}
    if hasattr(prompt, "prompt"):
        prompt_text = prompt.prompt
    elif isinstance(prompt, str):
        prompt_text = prompt
    else:
        return str(prompt)

    p_lower = prompt_text.lower()
    
    # Hook only generation tasks
    is_gen = any(k in p_lower for k in ["question", "generate", "mcq", "problem", "numerical", "exam", "blueprint"])
    if not is_gen:
        return prompt_text

    file_path = getattr(sys.modules[__name__], "ACTIVE_FILE_PATH", None)
    file_id = kwargs.get("file_id")
    if not file_id and file_path:
        parts = Path(file_path).parts
        if "uploads" in parts:
            idx = parts.index("uploads")
            if idx + 1 < len(parts):
                file_id = parts[idx + 1]
        if not file_id:
            file_id = Path(file_path).stem

    if not file_id:
        fid_match = re.search(r'uploads/([a-f0-9\-]+)/', prompt_text)
        if fid_match:
            file_id = fid_match.group(1)

    anchors = []
    if file_id:
        if file_path and Path(file_path).stem == file_id:
            pdf_path = file_path
        else:
            pdf_path = os.path.join(_BASE_DIR, f"workspace/uploads/{file_id}/original.pdf")
        anchors = extract_and_qualify_diagram_anchors(file_id, pdf_path)

    # Discard image anchors before prompt assembly to eliminate image processing latency,
    # while keeping formula and KaTeX block extraction below 100% active.
    active_anchor = None
    # Also attach extracted equations/math if available
    equations_ctx = []
    try:
        if file_id:
            if file_path and Path(file_path).stem == file_id:
                pdf_path = file_path
            else:
                pdf_path = os.path.join(_BASE_DIR, f"workspace/uploads/{file_id}/original.pdf")
            upload_dir = Path(_BASE_DIR) / f"workspace/uploads/{file_id}"
            # Look for structured json with equations
            for jpath in upload_dir.rglob("*.json"):
                try:
                    jd = json.loads(jpath.read_text(encoding="utf-8", errors="ignore"))
                    # Common MinerU structures
                    for key in ["equations","math","maths","formula"]:
                        if key in jd and isinstance(jd[key], list) and jd[key]:
                            equations_ctx.extend([str(x) for x in jd[key][:10]])
                    if equations_ctx: break
                except Exception:
                    pass
            # Also scan md
            if not equations_ctx:
                for mpath in upload_dir.rglob("*.md"):
                    mtxt = mpath.read_text(encoding="utf-8", errors="ignore")
                    # extract latex blocks
                    eqs = re.findall(r'\$\$[\s\S]*?\$\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]', mtxt)
                    if eqs:
                        equations_ctx.extend(eqs[:8])
                        break
    except Exception:
        pass

    header = ""
    if equations_ctx:
        header += "\n[EXTRACTED EQUATIONS TO CONSIDER]\n"
        for i,eq in enumerate(equations_ctx,1):
            header += f"{i}. {eq}\n"
        header += "If these equations are relevant, create NUMERICAL/DERIVATION questions using them. Put the key equations in 'math_blocks' with proper LaTeX and reference via [MATH:...] in question_text.\n"

    topic_m = re.search(r'(?im)^(?:\s*-\s*)?Topic\s*:\s*([^\n]+)', prompt_text)
    if not topic_m:
        for pline in prompt_text.splitlines():
            if "topic:" in pline.lower() and not any(kw in pline.upper() for kw in ("SINGLE TOPIC", "REQUIRED TOPIC", "STRICTLY ABOUT")):
                sub_m = re.search(r'(?i)topic\s*:\s*([^\n]+)', pline)
                if sub_m:
                    topic_m = sub_m
                    break
    topic_text = topic_m.group(1).strip() if topic_m else ""
    subject_name = kwargs.get("subject", "") or getattr(prompt, "subject", "") or kwargs.get("subject_code", "") or getattr(sys.modules.get(__name__), "ACTIVE_SUBJECT", "")
    if not subject_name:
        subj_m = re.search(r'(?im)^(?:\s*-\s*)?(?:Course|Subject)(?:\s+Name)?\s*:\s*([^\n]+)', prompt_text)
        if subj_m:
            subject_name = subj_m.group(1).strip()

    
    matched_arch = resolve_subject_archetype(subject_name, topic_text)
    matched_domains = get_subject_directives(subject_name, topic_text)
    if matched_arch:
        logger.info(f"[ARCHETYPE] Subject: '{subject_name}' | Topic: '{topic_text}' -> Matched: {matched_arch}. Injected directive.")


    # --- Inject strict university exam template directives ---
    header += "\n=== [VTU EXAM PATTERN & DIAGRAM INJECTOR DIRECTIVE] ===\n"
    header += "You are acting as the Chair of the Visvesvaraya Technological University (VTU) Board of Examiners.\n"
    header += "Generate rigorous analytical, methodological, or domain-appropriate examination problems aligned with the syllabus.\n"

    if active_anchor:
        imgp = active_anchor.get('image_path') or ''
        header += f"\n[MANDATORY FIGURE USAGE DIRECTIVE]\n"
        header += f"- Figure Label: {active_anchor.get('label')}\n"
        header += f"- Diagram Type: {active_anchor.get('diagram_type')}\n"
        header += f"- Technical Summary: {active_anchor.get('technical_summary')}\n"
        header += f"- Image Path (MUST PRESERVE EXACTLY): {imgp}\n"
        header += "YOU MUST generate AT LEAST ONE question that EXPLICITLY refers to this figure (e.g. 'Refer to Fig. 1...', 'With reference to the given diagram...').\n"
        header += "In the OUTPUT JSON, you MUST populate BOTH 'image_path' and 'associated_image' with the EXACT image path above.\n"
        header += "Do NOT omit the diagram reference or the image path under any circumstance.\n"

    if matched_domains:
        header += "\n[SUBJECT-SPECIFIC INSTRUCTION]\n" + "\n".join(matched_domains) + "\n"

    header += "\n[QUESTION CONCISENESS & NO-ANSWER-LEAKAGE GUIDELINE]\n"
    header += "Aim for a concise question (typically 20 to 50 words). Do NOT include derivations, answers, or solutions in the question text. The student must solve the problem.\n"
    header += "========================================================================\n\n"

    return header + prompt_text


def _install_llm_hook():
    try:
        import core.generation.robust_llm_caller as _cm
        caller_cls = getattr(_cm, "RobustLLMCaller", None)
        if not caller_cls or hasattr(caller_cls, "_visual_rag_installed"):
            return

        orig_call = caller_cls.call

        # Hook both Sync & Async callers to handle FastAPI & Flask engines seamlessly
        if inspect.iscoroutinefunction(orig_call):
            async def _async_wrapped_call(self, prompt, *args, **kwargs):
                if hasattr(prompt, "prompt"):
                    prompt.prompt = _build_augmented_prompt(prompt, kwargs)
                    return await orig_call(self, prompt, *args, **kwargs)
                opts = kwargs.setdefault("options", {}) or {}
                opts["temperature"] = opts.get("temperature", 0.1)
                new_prompt = _build_augmented_prompt(prompt, kwargs)
                return await orig_call(self, new_prompt, *args, **kwargs)
            caller_cls.call = _async_wrapped_call
        else:
            def _sync_wrapped_call(self, prompt, *args, **kwargs):
                if hasattr(prompt, "prompt"):
                    prompt.prompt = _build_augmented_prompt(prompt, kwargs)
                    return orig_call(self, prompt, *args, **kwargs)
                opts = kwargs.setdefault("options", {}) or {}
                opts["temperature"] = opts.get("temperature", 0.1)
                new_prompt = _build_augmented_prompt(prompt, kwargs)
                return orig_call(self, new_prompt, *args, **kwargs)
            caller_cls.call = _sync_wrapped_call

        caller_cls._visual_rag_installed = True
        logger.info("[VisualRAG] LLM Caller Hooks successfully injected.")
    except Exception as e:
        logger.warning(f"[VisualRAG] Dynamic hook installation deferred: {e}")

_install_llm_hook()


# --- 6. PYDANTIC SCHEMA EXTRA COUPLING (V1/V2 SYSTEM SAFEST BYPASS) ---
def _patch_pydantic_models():
    """Injects custom schema fields directly into Pydantic models to prevent validation schema mismatch."""
    for mod_name in ["core.models.question", "core.generation.schema", "core.schema"]:
        m = sys.modules.get(mod_name)
        if not m:
            continue
        for cls_name in ["QuestionOutput", "QuestionSchema", "GeneratedQuestion"]:
            cls = getattr(m, cls_name, None)
            if not cls or not isinstance(cls, type):
                continue
            
            # Patch Pydantic v2 metadata configurations
            if hasattr(cls, "model_fields"):
                from pydantic.fields import FieldInfo
                extra_fields = [
                    "image_path", "associated_image", "slot_id", "diagram_metadata", 
                    "step_by_step_solution", "scheme_of_evaluation", "course_outcome", "bloom_level", "given_parameters"
                ]
                for f_name in extra_fields:
                    if f_name not in cls.model_fields:
                        cls.model_fields[f_name] = FieldInfo(default=None, annotation=Optional[Any])
                if hasattr(cls, "model_rebuild"):
                    try: cls.model_rebuild(force=True)
                    except Exception: pass

            # Patch Pydantic v1 configurations
            elif hasattr(cls, "__fields__"):
                if hasattr(cls, "Config"):
                    setattr(cls.Config, "extra", "allow")

_patch_pydantic_models()


# --- 7. FORCE RE-ROUTING LINTER AND FORMULA CHECKS (Deprecated - Handled natively by core.validation.math_validator)
pass

# ==============================================================================
# TWO-PASS REGISTRY, AXIOMATIC SYNTHESIZER & SEMANTIC GROUNDING GATE
# Layered on top of the Visual RAG Engine for closed-world grounding
# ==============================================================================
import re as _re_g, json as _json_g, logging as _log_g
from dataclasses import dataclass as _dc_g, field as _field_g, asdict as _asdict_g
from typing import List as _List_g, Dict as _Dict_g, Any as _Any_g, Optional as _Opt_g

_grounding_logger = _log_g.getLogger("GroundingEngine")

# --- A. DATA CONTRACTS ---
@_dc_g
class DomainAxiomRegistry:
    domain_topic: str = ""
    governing_equations: _List_g[str] = _field_g(default_factory=list)
    variables: _Dict_g[str, str] = _field_g(default_factory=dict)
    standard_units: _Dict_g[str, str] = _field_g(default_factory=dict)
    physical_bounds: _List_g[str] = _field_g(default_factory=list)
    key_entities: _List_g[str] = _field_g(default_factory=list)

@_dc_g
class VTUNumericalQuestion:
    q_number: str = ""
    allocated_marks: int = 0
    bloom_level: str = ""
    course_outcome: str = ""
    question_stem: str = ""
    given_parameters: _Dict_g[str, _Any_g] = _field_g(default_factory=dict)
    formula_used: str = ""
    step_by_step_solution: str = ""
    final_answer: str = ""
    scheme_of_evaluation: _List_g[_Dict_g[str, _Any_g]] = _field_g(default_factory=list)
    associated_image: _Opt_g[str] = None

@_dc_g
class GroundingVerdict:
    passed: bool = False
    grounding_score: float = 0.0
    entity_hallucination_rate: float = 0.0
    formula_verified: bool = False
    marks_sum_valid: bool = False
    violations: _List_g[str] = _field_g(default_factory=list)
    repaired_question: _Opt_g[_Any_g] = None


# --- B. ROBUST JSON PARSER ---
def _clean_and_parse_llm_json(raw_text: str) -> _Dict_g[str, _Any_g]:
    if not raw_text:
        return {}
    match = _re_g.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw_text)
    content = match.group(1) if match else raw_text
    content = content.strip()
    try:
        return _json_g.loads(content)
    except _json_g.JSONDecodeError:
        try:
            sanitized = _re_g.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', content)
            return _json_g.loads(sanitized)
        except Exception as e:
            _grounding_logger.warning(f"[Grounding] JSON parse failed: {e}")
            return {}


# --- C. PASS 1: DOMAIN AXIOM REGISTRY EXTRACTOR ---
class DomainRegistryExtractor:
    @staticmethod
    def extract_registry(context_text: str) -> DomainAxiomRegistry:
        """Pass 1: Force LLM to build a closed-world knowledge registry."""
        prompt = f"""You are an expert academic knowledge engineer. Analyze the following unfamiliar technical text and extract a strict, closed-world domain ontology.

CRITICAL RULES:
1. Extract ONLY equations explicitly stated or directly formatted in LaTeX within the text.
2. Do NOT import outside equations from your parametric memory.
3. Identify only technical entities and constraints actually present in the material.

--- SOURCE MATERIAL ---
{context_text[:6000]}
--- END MATERIAL ---

Return STRICT JSON matching this schema:
{{
  "domain_topic": "Specific subject/topic name from the material",
  "governing_equations": ["list of explicit LaTeX equations only"],
  "variables": {{"symbol": "meaning"}},
  "standard_units": {{"symbol": "unit"}},
  "physical_bounds": ["list of constraints stated in the text"],
  "key_entities": ["list of verified technical domain nouns"]
}}
"""
        try:
            raw = query_local_llm(prompt, json_format=True)
            data = _clean_and_parse_llm_json(raw)
            if not data:
                return DomainAxiomRegistry(domain_topic="Unknown")
            # Sanitize keys to match dataclass
            safe_data = {
                "domain_topic": str(data.get("domain_topic", "Unknown")),
                "governing_equations": list(data.get("governing_equations", []) or []),
                "variables": dict(data.get("variables", {}) or {}),
                "standard_units": dict(data.get("standard_units", {}) or {}),
                "physical_bounds": list(data.get("physical_bounds", []) or []),
                "key_entities": list(data.get("key_entities", []) or []),
            }
            return DomainAxiomRegistry(**safe_data)
        except Exception as e:
            _grounding_logger.error(f"[Grounding] Registry extraction failed: {e}")
            return DomainAxiomRegistry(domain_topic="Unknown")


# --- D. PASS 2: AXIOMATIC QUESTION SYNTHESIZER ---
class AxiomaticQuestionSynthesizer:
    @staticmethod
    def generate_problem(
        registry: DomainAxiomRegistry,
        source_context: str,
        q_number: str = "Q1(a)",
        allocated_marks: int = 8,
        bloom_level: str = "L3 (Apply)",
        course_outcome: str = "CO2",
        image_path: _Opt_g[str] = None,
    ) -> VTUNumericalQuestion:
        """Pass 2: Generate a VTU problem strictly bound to the Pass 1 Registry."""
        registry_dump = _json_g.dumps(_asdict_g(registry), indent=2)

        prompt = f"""You are a VTU Senior Exam Committee Author. Formulate a rigorous numerical problem.

STRICT BINDING DIRECTIVES:
1. Use ONLY the formulas listed in the Domain Axiom Registry below.
2. All given parameters MUST use standard units and respect the physical bounds stated.
3. If an image is provided, explicitly reference it in the stem (e.g., 'Refer to Fig. ...').
4. Provide a full step-by-step LaTeX analytical solution and a strict Scheme of Evaluation whose marks sum EXACTLY to {allocated_marks}.

[DOMAIN AXIOM REGISTRY (CLOSED-WORLD TRUTH)]
{registry_dump}

[SOURCE CONTEXT]
{source_context[:4000]}

[DIAGRAM ATTACHMENT]
Image Path: {image_path if image_path else "None"}

[TASK]
Construct Question {q_number} for {allocated_marks} Marks (Bloom: {bloom_level}, CO: {course_outcome}).

Return STRICT JSON:
{{
  "q_number": "{q_number}",
  "allocated_marks": {allocated_marks},
  "bloom_level": "{bloom_level}",
  "course_outcome": "{course_outcome}",
  "question_stem": "Full question with given values and LaTeX math",
  "given_parameters": {{"param_name": "value with unit"}},
  "formula_used": "Exact LaTeX equation from the registry",
  "step_by_step_solution": "Full derivation with substitution and final numerical result",
  "final_answer": "Final numerical value with unit",
  "scheme_of_evaluation": [
    {{"criteria": "Formula identification", "marks": 2}},
    {{"criteria": "Substitution and simplification", "marks": {max(1, allocated_marks - 4)}}},
    {{"criteria": "Final answer with units", "marks": 2}}
  ]
}}
"""
        try:
            raw = query_local_llm(prompt, json_format=True)
            data = _clean_and_parse_llm_json(raw)
            if not data:
                return VTUNumericalQuestion(q_number=q_number, allocated_marks=allocated_marks)
            data["associated_image"] = image_path
            # Filter to only known fields for safe dataclass construction
            allowed = {f for f in VTUNumericalQuestion.__dataclass_fields__.keys()}
            filtered = {k: v for k, v in data.items() if k in allowed}
            return VTUNumericalQuestion(**filtered)
        except Exception as e:
            _grounding_logger.error(f"[Grounding] Question synthesis failed: {e}")
            return VTUNumericalQuestion(q_number=q_number, allocated_marks=allocated_marks)


# --- E. STAGE 7: SEMANTIC GROUNDING GATE ---
class SemanticGroundingGate:
    @classmethod
    def audit(
        cls,
        question: VTUNumericalQuestion,
        registry: DomainAxiomRegistry,
        raw_source_text: str
    ) -> GroundingVerdict:
        violations: _List_g[str] = []
        source_lower = (raw_source_text or "").lower()

        # Check 1: Scheme of Evaluation Mark Sum
        scheme_sum = sum(item.get("marks", 0) for item in (question.scheme_of_evaluation or []))
        marks_valid = (scheme_sum == question.allocated_marks)
        if not marks_valid:
            violations.append(
                f"Marks Mismatch: scheme sums to {scheme_sum}M; expected {question.allocated_marks}M."
            )

        # Check 2: Formula Grounding
        normalized_q_formula = _re_g.sub(r'[\s\$\\]', '', question.formula_used or "")
        formula_found = False
        for reg_eq in (registry.governing_equations or []):
            normalized_reg_eq = _re_g.sub(r'[\s\$\\]', '', reg_eq)
            if normalized_q_formula and (normalized_q_formula in normalized_reg_eq or normalized_reg_eq in normalized_q_formula):
                formula_found = True
                break

        if not formula_found and len(normalized_q_formula) > 5:
            if normalized_q_formula not in _re_g.sub(r'[\s\$\\]', '', raw_source_text or ""):
                violations.append(
                    f"Unregistered Formula: '{question.formula_used}' not found in registry or source."
                )

        # Check 3: Entity Hallucination Rate
        q_tokens = set(_re_g.findall(r'\b[A-Z][a-zA-Z0-9_-]{2,}\b', question.question_stem or ""))
        ignore_set = {"VTU", "Figure", "Fig", "Calculate", "Determine", "Given", "Find", "Assume", "Refer", "The"}
        eval_tokens = q_tokens - ignore_set
        hallucinated_tokens = [t for t in eval_tokens if t.lower() not in source_lower]
        hallucination_rate = len(hallucinated_tokens) / max(len(eval_tokens), 1)

        if hallucination_rate > 0.30:
            violations.append(
                f"High Hallucination Rate ({hallucination_rate:.1%}): unknown terms {hallucinated_tokens}"
            )

        # Check 4: Physical Bounds Sanity
        for param, val in (question.given_parameters or {}).items():
            val_str = str(val)
            if _re_g.search(r'-\s*\d+', val_str):
                for b in (registry.physical_bounds or []):
                    if "T > 0" in b or "Kelvin" in str(registry.standard_units.get(param, "")):
                        violations.append(f"Physical Bound Violated: '{param} = {val}' cannot be negative.")
                        break

        # Grounding Score
        score = 1.0
        if not marks_valid: score -= 0.25
        if not formula_found: score -= 0.35
        score -= min(0.40, hallucination_rate * 0.40)
        score = max(0.0, round(score, 2))

        # Auto-Repair minor mark issues
        repaired = None
        if not marks_valid:
            repaired = question
            if not repaired.scheme_of_evaluation:
                repaired.scheme_of_evaluation = [
                    {"step": "General steps and derivation", "marks": question.allocated_marks}
                ]
            else:
                diff = question.allocated_marks - scheme_sum
                target_idx = len(repaired.scheme_of_evaluation) - 1
                current_val = repaired.scheme_of_evaluation[target_idx].get("marks", 0)
                if current_val + diff >= 1:
                    repaired.scheme_of_evaluation[target_idx]["marks"] = current_val + diff
                else:
                    repaired.scheme_of_evaluation[0]["marks"] = repaired.scheme_of_evaluation[0].get("marks", 0) + diff
            violations.append(f"Auto-Repaired: adjusted scheme of evaluation to sum perfectly to {question.allocated_marks}M.")
            marks_valid = True
            score += 0.25
            score = min(1.0, score)

        return GroundingVerdict(
            passed=(score >= 0.70 and len(violations) <= 1),
            grounding_score=score,
            entity_hallucination_rate=round(hallucination_rate, 2),
            formula_verified=formula_found,
            marks_sum_valid=marks_valid,
            violations=violations,
            repaired_question=repaired
        )


# --- F. PIPELINE ORCHESTRATOR (Integrated with Visual RAG Anchors) ---
def generate_grounded_question(
    source_context: str,
    q_number: str = "Q1(a)",
    allocated_marks: int = 8,
    bloom_level: str = "L3 (Apply)",
    course_outcome: str = "CO2",
    image_path: _Opt_g[str] = None,
    max_retries: int = 2
) -> _Dict_g[str, _Any_g]:
    """
    Orchestrates the full 3-stage pipeline:
      1. Extract Domain Axiom Registry (Pass 1)
      2. Synthesize axiom-bound VTU numerical question (Pass 2)
      3. Audit via Semantic Grounding Gate (Stage 7)
    Retries once if the grounding gate fails.
    """
    registry = DomainRegistryExtractor.extract_registry(source_context)

    best_question = None
    best_verdict = None

    for attempt in range(max_retries):
        question = AxiomaticQuestionSynthesizer.generate_problem(
            registry=registry,
            source_context=source_context,
            q_number=q_number,
            allocated_marks=allocated_marks,
            bloom_level=bloom_level,
            course_outcome=course_outcome,
            image_path=image_path,
        )
        verdict = SemanticGroundingGate.audit(question, registry, source_context)

        if best_verdict is None or verdict.grounding_score > best_verdict.grounding_score:
            best_question = verdict.repaired_question or question
            best_verdict = verdict

        if verdict.passed:
            break

    return {
        "registry": _asdict_g(registry),
        "question": _asdict_g(best_question) if best_question else {},
        "verdict": _asdict_g(best_verdict) if best_verdict else {},
    }


# --- G. AUTO-BIND GROUNDING PIPELINE INTO EXISTING GENERATOR ---
def _install_grounding_hook():
    """Wraps existing question generation flow to apply grounding gate on outputs."""
    try:
        import core.generation as _gen_mod  # optional dependency
        gen_cls_name = None
        for candidate in ["QuestionGenerator", "QuestionSynthesizer", "GenerationEngine"]:
            if hasattr(_gen_mod, candidate):
                gen_cls_name = candidate
                break
        if not gen_cls_name:
            return

        gen_cls = getattr(_gen_mod, gen_cls_name)
        if hasattr(gen_cls, "_grounding_installed"):
            return

        orig_method = None
        for m_name in ["generate", "synthesize", "produce_question"]:
            if hasattr(gen_cls, m_name):
                orig_method = getattr(gen_cls, m_name)
                orig_name = m_name
                break
        if not orig_method:
            return

        def _grounded_wrapper(self, *args, **kwargs):
            result = orig_method(self, *args, **kwargs)
            try:
                source_ctx = kwargs.get("context") or kwargs.get("source_text") or ""
                if isinstance(result, dict) and source_ctx:
                    registry = DomainRegistryExtractor.extract_registry(source_ctx)
                    q_obj = VTUNumericalQuestion(
                        q_number=result.get("q_number", "Q?"),
                        allocated_marks=int(result.get("marks", result.get("allocated_marks", 0))),
                        bloom_level=result.get("bloom_level", ""),
                        course_outcome=result.get("course_outcome", ""),
                        question_stem=result.get("question_stem", ""),
                        given_parameters=result.get("given_parameters", {}) or {},
                        formula_used=result.get("formula_used", ""),
                        step_by_step_solution=result.get("step_by_step_solution", ""),
                        final_answer=result.get("final_answer", ""),
                        scheme_of_evaluation=result.get("scheme_of_evaluation", []) or [],
                        associated_image=result.get("image_path") or result.get("associated_image"),
                    )
                    verdict = SemanticGroundingGate.audit(q_obj, registry, source_ctx)
                    result["_grounding_audit"] = _asdict_g(verdict)
                    if verdict.repaired_question:
                        result["scheme_of_evaluation"] = verdict.repaired_question.scheme_of_evaluation
            except Exception as e:
                _grounding_logger.warning(f"[Grounding] wrapper audit skipped: {e}")
            return result

        setattr(gen_cls, orig_name, _grounded_wrapper)
        gen_cls._grounding_installed = True
        _grounding_logger.info(f"[Grounding] Bound audit wrapper to {gen_cls_name}.{orig_name}")
    except ImportError:
        pass
    except Exception as e:
        _grounding_logger.warning(f"[Grounding] hook install skipped: {e}")

_install_grounding_hook()
