import math
import re

SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",

    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",

    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",

    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",

    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",

    "android": "android",
    "firebase": "firebase",

    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",

    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

_MULTIWORD_KEYS = sorted(
    [k for k in SKILL_ALIASES if re.search(r"[\s\-/.]", k)],
    key=lambda s: -len(s),
)


def normalize_skills(raw):
    canonical = []
    for chunk in raw.split(","):
        chunk = chunk.strip().lower()
        if not chunk:
            continue

        if chunk in SKILL_ALIASES:
            canonical.append(SKILL_ALIASES[chunk])
            continue

        matched = None
        for key in _MULTIWORD_KEYS:
            if key in chunk:
                matched = key
                break
        if matched is not None:
            canonical.append(SKILL_ALIASES[matched])
            continue

        for tok in re.split(r"[\s\-/.]+", chunk):
            if tok in SKILL_ALIASES:
                canonical.append(SKILL_ALIASES[tok])
                break

    seen, out = set(), []
    for s in canonical:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


RESUMES = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

JOBS = [
    {
        "id": "JD-1", "company": "Kakao", "role": "ML Engineer",
        "required":  "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "preferred": "NLP, BERT, Feature Engineering, Statistics",
    },
    {
        "id": "JD-2", "company": "Naver", "role": "Backend Engineer",
        "required":  "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "preferred": "REST API, CI/CD, Redis",
    },
    {
        "id": "JD-3", "company": "Line", "role": "Frontend Engineer",
        "required":  "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "preferred": "Node.js, GraphQL, Redux, Jest, AWS",
    },
]


def build_index(resumes):
    cleaned = [(name, normalize_skills(raw)) for name, raw in resumes]

    vocab = sorted({s for _, sk in cleaned for s in sk})

    df = {s: 0 for s in vocab}
    for _, skills in cleaned:
        for s in skills:
            df[s] += 1

    n_docs = len(cleaned)
    idf = {s: math.log(n_docs / df[s]) for s in vocab}

    vectors = []
    for name, skills in cleaned:
        n = len(skills)
        tf = 1.0 / n if n else 0.0
        vec = {s: tf * idf[s] for s in skills}
        vectors.append((name, skills, vec))
    return vocab, df, idf, vectors


def jd_vector(jd, vocab):
    raw = jd["required"] + ", " + jd["preferred"]
    skills = set(normalize_skills(raw))
    vocab_set = set(vocab)
    return {s: 1.0 for s in skills if s in vocab_set}, skills


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(a[s] * b[s] for s in set(a) & set(b))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def main():
    vocab, df, idf, resume_vecs = build_index(RESUMES)

    print("=" * 72)
    print(f"VOCABULARY  ({len(vocab)} canonical skills)")
    print("=" * 72)
    print(", ".join(vocab))
    print()

    print("=" * 72)
    print("NORMALISED + DEDUPED RESUME SKILLS")
    print("=" * 72)
    for name, skills, _ in resume_vecs:
        print(f"  {name:18s} (N={len(skills)})  ->  {skills}")
    print()

    print("=" * 72)
    print("DOCUMENT FREQUENCY (df) AND IDF")
    print("=" * 72)
    for s in vocab:
        print(f"  {s:25s}  df={df[s]}   idf={idf[s]:.4f}")
    print()

    final_lines = []
    for jd in JOBS:
        jvec, jset = jd_vector(jd, vocab)
        scored = [(name, cosine(rvec, jvec)) for name, _, rvec in resume_vecs]
        scored.sort(key=lambda x: (-x[1], x[0]))

        print("=" * 72)
        print(f"{jd['id']} - {jd['company']} ({jd['role']})")
        print("=" * 72)
        print(f"  JD skills in vocab : {sorted(jvec.keys())}")
        dropped = jset - set(jvec.keys())
        if dropped:
            print(f"  Dropped (not in resume vocab): {sorted(dropped)}")
        print("  Full ranking:")
        for name, score in scored:
            print(f"    {name:18s} {score:.4f}")
        print()

        top3 = scored[:3]
        line = f"{jd['id']} - {jd['company']} ({jd['role']})\n"
        line += ", ".join(f"{n}({s:.2f})" for n, s in top3)
        final_lines.append(line)

    print("=" * 72)
    print("FINAL SUBMISSION OUTPUT")
    print("=" * 72)
    for ln in final_lines:
        print(ln)
        print()


if __name__ == "__main__":
    main()
