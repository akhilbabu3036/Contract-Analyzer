import os
import re
import json
from unittest import result
from urllib import response
import fitz
import faiss
import numpy as np
import ollama

from docx import Document
from sentence_transformers import SentenceTransformer

def extract_pdf_text(pdf_file):

    if isinstance(pdf_file, bytes):
        doc = fitz.open(stream=pdf_file, filetype="pdf")
    else:
        doc = fitz.open(pdf_file)

    pages = []

    for page_number, page in enumerate(doc, start=1):

        pages.append({
            "page": page_number,
            "text": page.get_text()
        })

    doc.close()

    return pages


def extract_docx_text(docx_file):

    if isinstance(docx_file, bytes):
        from io import BytesIO
        doc = Document(BytesIO(docx_file))
    else:
        doc = Document(docx_file)

    text = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            text.append(paragraph.text)

    return [{
        "page": None,
        "text": "\n".join(text)
    }]


def process_document(file_data, filename):

    extension = os.path.splitext(filename)[1].lower()

    if extension == ".pdf":
        return extract_pdf_text(file_data)

    elif extension == ".docx":
        return extract_docx_text(file_data)

    else:
        raise ValueError("Unsupported document format")

def create_chunks(pages, chunk_size=500, overlap=100):

    chunks = []

    for page_data in pages:

        text = page_data["text"]
        page_number = page_data["page"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "page": page_number,
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def create_vector_store(chunks):

    chunk_texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])

    index.add(embeddings)

    return index, chunks

def search_contract(query, index, chunks, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype("float32")

    distances, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for distance, idx in zip(distances[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "distance": float(distance)
        })

    return results

def generate_response(prompt, json_mode=False):

    output_format = json_mode if json_mode else ""

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        format=output_format,
        options={
            "temperature": 0,
            "num_ctx": 2048,
            "num_predict": 1200,
            "num_gpu": 0
        }
    )

    return response["message"]["content"]


def rag_pipeline(question, index, chunks, chat_history=None, top_k=3):

    # 1. Retrieve relevant contract chunks
    retrieved_chunks = search_contract(
        question,
        index,
        chunks,
        top_k=top_k
    )

    # 2. Build contract context
    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context += f"""
SOURCE {i}
PDF PAGE: {chunk['page']}
CONTENT:
{chunk['text']}
-------------------------
"""

    # 3. Build conversation history
    conversation = ""

    if chat_history:
        for message in chat_history[-6:]:
            role = message["role"].upper()
            content = message["content"]

            conversation += f"{role}: {content}\n"

    # 4. Construct prompt
    prompt = f"""
You are an AI Contract Analysis Assistant.

Answer the user's latest question using ONLY the contract
information provided below.

CONVERSATION HISTORY:
{conversation}

CONTRACT INFORMATION:
{context}

LATEST USER QUESTION:
{question}

RULES:
1. Use previous conversation messages to understand follow-up questions.
2. Answer using only the supplied contract information.
3. Do not invent information.
4. If information is unavailable, clearly say so.
5. Explain the answer in simple language.
6. Mention relevant PDF page numbers.
7. Do not provide definitive legal conclusions.
8. Distinguish explicit contract terms from reasonable interpretations.
9. Always prioritize the latest user question.

Provide your answer:
"""

    # 5. Generate answer using Llama
    answer = generate_response(prompt)

    # 6. Return answer and sources
    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks
    }

def summarize_contract(pages):

    # Combine all extracted pages
    contract_text = ""

    for page in pages:
        contract_text += f"""
        PDF PAGE: {page['page']}
        {page['text']}
        """

    prompt = f"""
    You are an AI Contract Analysis Assistant.

    Analyze the following contract and generate a structured summary.

    Include these sections:

    1. Contract Type
    2. Parties Involved
    3. Effective Date
    4. Contract Duration
    5. Compensation and Payment Terms
    6. Roles and Responsibilities
    7. Confidentiality Obligations
    8. Termination Conditions
    9. Other Important Clauses
    10. Missing or Unclear Information

    Instructions:
    - Use only information present in the contract.
    - Do not invent missing information.
    - Clearly identify information that is not specified.
    - Keep the summary concise and understandable.
    - Do not provide definitive legal conclusions.

    CONTRACT:
    {contract_text}

    Generate the structured summary:
    """

    summary = generate_response(prompt)

    return summary

def extract_clauses(pages):

    import json

    # Prepare contract text with physical page numbers
    full_text = ""

    for page in pages:
        full_text += (
            f"\n--- PDF PAGE {page['page']} ---\n"
            f"{page['text']}\n"
        )

    prompt = f"""
You are an expert contract analysis assistant.

Analyze the uploaded contract and extract its actual clauses.

The contract can be of ANY type:
Employment, Rental, NDA, Service, Partnership,
Sales, Licensing, Loan or any other agreement.

INSTRUCTIONS:

1. Identify the contract type.
2. Extract only clauses that actually exist.
3. Preserve original clause numbers and headings.
4. Do not invent clauses.
5. Do not generate missing or absent clauses.
6. Do not repeat clauses.
7. Do not create multiple entries for the same clause.
8. Use the physical PDF page number.
9. Include the original clause text.
10. Explain each clause briefly.
11. Do not assume a fixed set of clause categories.
12. If a clause spans multiple pages, use its starting page.

For every clause return:

- clause_name
- clause_number
- page
- original_text
- concise_explanation
- key_points

Return only the requested JSON structure.

CONTRACT:

{full_text}
"""

    schema = {
        "type": "object",
        "properties": {
            "contract_type": {
                "type": "string"
            },
            "clauses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "clause_name": {"type": "string"},
                        "clause_number": {"type": "string"},
                        "page": {"type": "integer"},
                        "original_text": {"type": "string"},
                        "concise_explanation": {"type": "string"},
                        "key_points": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": [
                        "clause_name",
                        "clause_number",
                        "page",
                        "original_text",
                        "concise_explanation",
                        "key_points"
                    ]
                }
            }
        },
        "required": ["contract_type", "clauses"]
    }

    # Generate structured JSON using Ollama
    response = generate_response(
        prompt,
        json_mode=schema
    )

    # Parse response
    try:
        result = json.loads(response)

    except json.JSONDecodeError as e:

        print("JSON parsing error:", e)
        print("Raw Llama response:")
        print(response)

        raise ValueError(
            "Llama did not return valid JSON."
        )

    # Validate overall structure
    if not isinstance(result, dict):
        raise ValueError("Unexpected JSON structure.")

    if "clauses" not in result:
        raise ValueError("Missing clauses field.")

    # Remove duplicates
    unique_clauses = []
    seen = set()

    for clause in result["clauses"]:

        if not isinstance(clause, dict):
            continue

        key = (
            clause.get("clause_number", "").strip().lower(),
            clause.get("clause_name", "").strip().lower()
        )

        if key in seen:
            continue

        seen.add(key)

        unique_clauses.append(clause)

    return {
        "contract_type": result.get(
            "contract_type", "Unknown"
        ),
        "clauses": unique_clauses
    }


def detect_risk_candidates(pages):

    rules = [
        {
            "rule_id": "NON_COMPETE",
            "issue_title": "Broad post-employment restriction",
            "risk_category": "Employment",
            "severity": "Medium",
            "patterns": [
                r"not to work for.{0,150}competes",
                r"competes directly or indirectly"
            ]
        },

        {
            "rule_id": "IP_OWNERSHIP",
            "issue_title": "Intellectual property ownership",
            "risk_category": "Intellectual Property",
            "severity": "Medium",
            "patterns": [
                r"work product",
                r"intellectual property"
            ]
        },

        {
            "rule_id": "INDEMNIFICATION",
            "issue_title": "Potentially broad indemnification",
            "risk_category": "Financial",
            "severity": "Medium",
            "patterns": [
                r"indemnify",
                r"all losses, claims, costs and expenses"
            ]
        },

        {
            "rule_id": "CONFIDENTIALITY",
            "issue_title": "Confidentiality obligations",
            "risk_category": "Confidentiality",
            "severity": "Low",
            "patterns": [
                r"definition of confidential information",
                r"confidential information to any person"
            ]
        },

        {
            "rule_id": "LEAVE_POLICY",
            "issue_title": "Missing or unclear leave policy details",
            "risk_category": "Employment",
            "severity": "Medium",
            "patterns": [
                r"copy of the leave policy is not attached",
                r"leave entitlement.*current written leave policy"
            ]
        },

        {
            "rule_id": "GARDEN_LEAVE",
            "issue_title": "Unclear garden leave conditions",
            "risk_category": "Employment",
            "severity": "Medium",
            "patterns": [
                r"garden leave during",
                r"does not describe how access"
            ]
        },

        {
            "rule_id": "PAYMENT_TERMS",
            "issue_title": "Potentially unclear payment conditions",
            "risk_category": "Financial",
            "severity": "Medium",
            "patterns": [
                r"timing for payment of final settlement",
                r"treatment of disputed expense claims"
            ]
        }
    ]

    candidates = []

    # Search each page separately
    for page_data in pages:

        page_number = page_data["page"]
        page_text = page_data["text"]

        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', page_text)

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            for rule in rules:

                matched = False

                for pattern in rule["patterns"]:

                    if re.search(pattern, sentence, re.IGNORECASE):
                        matched = True
                        break

                if matched:

                    candidate = {
                        "rule_id": rule["rule_id"],
                        "issue_title": rule["issue_title"],
                        "risk_category": rule["risk_category"],
                        "severity": rule["severity"],
                        "page": page_number,
                        "supporting_quote": sentence
                    }

                    candidates.append(candidate)
                    break

    # Remove duplicate findings
    unique_candidates = []
    seen = set()

    for candidate in candidates:

        normalized_quote = " ".join(
            candidate["supporting_quote"].lower().split()
        )

        key = (
            candidate["rule_id"],
            normalized_quote
        )

        if key not in seen:

            seen.add(key)
            unique_candidates.append(candidate)

    return unique_candidates

def verify_risk_candidates(candidates, pages):

    verified_candidates = []

    for candidate in candidates:

        page_number = candidate["page"]
        quote = candidate["supporting_quote"]

        # Find the corresponding document page
        page_data = next(
            (p for p in pages if p["page"] == page_number),
            None
        )

        if page_data is None:
            continue

        # Normalize whitespace for reliable matching
        normalized_quote = " ".join(
            quote.lower().split()
        )

        normalized_page_text = " ".join(
            page_data["text"].lower().split()
        )

        # Verify that the evidence appears on the reported page
        if normalized_quote in normalized_page_text:

            verified_candidate = candidate.copy()
            verified_candidate["evidence_verified"] = True

            verified_candidates.append(verified_candidate)

    return verified_candidates

def prepare_candidates_for_analysis(verified_candidates):

    excluded_rules = {
        "CONFIDENTIALITY"
    }

    filtered_candidates = []

    for candidate in verified_candidates:

        # Exclude ordinary confidentiality obligations
        if (
            candidate["rule_id"] == "CONFIDENTIALITY"
            and "does not expressly list exclusions"
            not in candidate["supporting_quote"].lower()
        ):
            continue

        filtered_candidates.append(candidate)

    return filtered_candidates

def find_quote_page(quote, pages):

    if not quote or quote.strip().lower() in ["none", "null"]:
        return None

    normalized_quote = " ".join(quote.lower().split())

    for page in pages:

        normalized_text = " ".join(
            page["text"].lower().split()
        )

        if normalized_quote in normalized_text:
            return page["page"]

    return None

def analyze_risk_candidates(candidates):

    import json

    all_findings = []

    batch_size = 2

    for start in range(0, len(candidates), batch_size):

        batch = candidates[start:start + batch_size]

        candidate_text = ""

        for i, candidate in enumerate(batch, start=1):

            candidate_text += f"""
Finding {i}
Rule ID: {candidate['rule_id']}
Issue: {candidate['issue_title']}
Category: {candidate['risk_category']}
Initial Severity: {candidate['severity']}
PDF Page: {candidate['page']}
Evidence: {candidate['supporting_quote']}
"""

        prompt = f"""
You are an AI contract analysis assistant.

Evaluate the following contract risk candidates.

Instructions:
1. Use only the supplied evidence.
2. Do not invent contractual terms.
3. Exclude normal contractual obligations that do not indicate a meaningful concern.
4. Identify ambiguity, excessive scope, missing safeguards, or potentially unfavorable terms.
5. Do not make definitive legal conclusions.
6. Preserve the supplied page number.
7. Keep explanations concise.
8. Suggested clarifications should be practical.

Return a JSON object with this structure:

{{
    "findings": [
        {{
            "issue_title": "string",
            "risk_category": "string",
            "severity": "Low, Medium, or High",
            "clause_number": "string",
            "explanation": "string",
            "supporting_quote": "string",
            "suggested_clarification": "string",
            "page": 1
        }}
    ]
}}

If no meaningful concern exists, return an empty findings array.

Candidates:

{candidate_text}
"""

        schema = {
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue_title": {"type": "string"},
                            "risk_category": {"type": "string"},
                            "severity": {
                                "type": "string",
                                "enum": ["Low", "Medium", "High"]
                            },
                            "clause_number": {"type": "string"},
                            "explanation": {"type": "string"},
                            "supporting_quote": {"type": "string"},
                            "suggested_clarification": {"type": "string"},
                            "page": {"type": "integer"}
                        },
                        "required": [
                            "issue_title",
                            "risk_category",
                            "severity",
                            "clause_number",
                            "explanation",
                            "supporting_quote",
                            "suggested_clarification",
                            "page"
                        ]
                    }
                }
            },
            "required": ["findings"]
        }

        print(
            f"Analysing batch "
            f"{start // batch_size + 1}..."
        )

        response = generate_response(
            prompt,
            json_mode=schema
        )
        print("\n===== RAW AI FINDING =====")
        print(response)
        print("==========================\n")
        try:
            result = json.loads(response)

            all_findings.extend(
                result.get("findings", [])
            )

        except json.JSONDecodeError as e:

            print("JSON parsing failed for this batch.")
            print("Error:", e)
            print("Raw response:")
            print(response)

            raise ValueError(
                "Llama returned incomplete JSON. "
                "Try reducing batch_size to 1."
            )


    return {"findings": all_findings}

def validate_ai_findings(ai_findings, verified_candidates):

    import re

    validated = []

    def normalize_quote(text):
        # Remove punctuation and convert to lowercase
        return re.findall(r"[a-z0-9]+", text.lower())

    for finding in ai_findings:

        ai_page = finding.get("page")

        ai_quote = normalize_quote(
            finding.get("supporting_quote", "")
        )

        matched_candidate = None

        for candidate in verified_candidates:

            candidate_page = candidate.get("page")

            candidate_quote = normalize_quote(
                candidate.get("supporting_quote", "")
            )

            # Page must match
            if ai_page != candidate_page:
                continue

            if not ai_quote or not candidate_quote:
                continue

            # Check whether AI quotation appears
            # as a sequence of words in original evidence
            for i in range(
                len(candidate_quote) - len(ai_quote) + 1
            ):

                if candidate_quote[i:i + len(ai_quote)] == ai_quote:

                    matched_candidate = candidate
                    break

            if matched_candidate:
                break

        if matched_candidate:

            validated_finding = finding.copy()

            # Preserve original contract evidence
            validated_finding["supporting_quote"] = (
                matched_candidate["supporting_quote"]
            )

            validated_finding["page"] = (
                matched_candidate["page"]
            )

            validated.append(validated_finding)

        else:
            print(
                f"Rejected finding: "
                f"{finding.get('issue_title', 'Unknown')} "
                f"- Evidence mismatch"
            )

    print("\nAI findings received:", len(ai_findings))
    print("Validated findings:", len(validated))

    return validated
def generate_risk_report(validated_findings):

    severity_summary = {
        "High": 0,
        "Medium": 0,
        "Low": 0
    }

    for finding in validated_findings:

        severity = finding.get("severity", "Low")

        if severity in severity_summary:
            severity_summary[severity] += 1

    return {
        "total_findings": len(validated_findings),
        "severity_summary": severity_summary,
        "findings": validated_findings
    }

# ============================================================
# KEY INFORMATION EXTRACTION
# ============================================================

def extract_key_information(pages):

    import json

    # Combine all extracted document pages
    full_text = ""

    for page in pages:

        full_text += f"""
        --- PDF PAGE {page['page']} ---

        {page['text']}

        """

    # Prompt for Llama
    prompt = f"""
    You are an expert AI Contract Information Extraction Assistant.

    Analyze the contract and extract important information.

    The contract may be of any type:
    Employment Agreement, Rental Agreement, NDA,
    Service Agreement, Partnership Agreement, etc.

    GENERAL RULES:

    1. Extract only information explicitly stated in the contract.
    2. Never invent or assume missing information.
    3. If information is unavailable, return "Not specified".
    4. Preserve names, dates, amounts and durations accurately.
    5. Include the physical PDF page number.
    6. Identify all parties and their contractual roles.
    7. Do not provide legal conclusions.

    FIELD-SPECIFIC RULES:

    1. RENEWAL TERMS:
       Extract only provisions about extending or renewing
       the agreement.
       Do not use termination conditions as renewal terms.
       If renewal provisions are absent, return "Not specified".

    2. TERMINATION CONDITIONS:
       Extract the actual conditions under which the agreement
       can be terminated.

    3. EXPIRY DATE:
       Extract the expiry date exactly as written.
       Do not calculate or assume an expiry date.

    4. CONTRACT DURATION:
       Extract the duration exactly as stated.
       Do not calculate it using start and end dates.

    5. RESPONSIBILITIES:
       Identify responsibilities separately for each party.
       Keep descriptions concise and meaningful.

    6. PAYMENT:
       Identify the amount, currency and payment frequency.
       Do not confuse payment deadlines with payment frequency.

    7. PAGE REFERENCES:
       Use the actual physical PDF page number.
       Do not invent page numbers.

    8. DUPLICATE INFORMATION:
       Do not repeat the same contractual provision under
       multiple unrelated fields.

    CONTRACT DOCUMENT:

    {full_text}

    Extract the following:

    - Contract type
    - Parties and roles
    - Effective date
    - Expiry date
    - Contract duration
    - Payment amount
    - Payment frequency
    - Notice period
    - Renewal terms
    - Termination conditions
    - Responsibilities of each party
    - Governing law
    - Jurisdiction
    """

    # JSON output schema
    schema = {

        "type": "object",

        "properties": {

            "contract_type": {
                "type": "string"
            },

            "parties": {

                "type": "array",

                "items": {

                    "type": "object",

                    "properties": {

                        "name": {
                            "type": "string"
                        },

                        "role": {
                            "type": "string"
                        },

                        "page": {
                            "type": "integer"
                        }

                    },

                    "required": [
                        "name",
                        "role",
                        "page"
                    ]

                }

            },

            "details": {

                "type": "array",

                "items": {

                    "type": "object",

                    "properties": {

                        "field": {
                            "type": "string"
                        },

                        "value": {
                            "type": "string"
                        },

                        "page": {
                            "type": "integer"
                        }

                    },

                    "required": [
                        "field",
                        "value",
                        "page"
                    ]

                }

            }

        },

        "required": [
            "contract_type",
            "parties",
            "details"
        ]

    }

    # Generate AI response
    response = generate_response(
        prompt,
        json_mode=schema
    )

    # Convert JSON response into Python dictionary
    try:

        result = json.loads(response)

    except json.JSONDecodeError as e:

        print("Key information JSON parsing failed:", e)
        print("Raw response:", response)

        raise ValueError(
            "Llama returned invalid JSON. "
            "Please try extracting the information again."
        )

    return result


# ============================================================
# KEY INFORMATION VALIDATION
# ============================================================

def validate_key_information(result):

    import re
    from datetime import datetime

    warnings = []

    # Normalize field names to lowercase
    details = {}

    for item in result.get("details", []):

        field = item.get("field", "").strip().lower()

        value = item.get("value", "Not specified")

        details[field] = value

    # Important fields
    important_fields = [
        "effective date",
        "expiry date",
        "contract duration",
        "payment amount",
        "notice period"
    ]

    # Check missing information
    for field in important_fields:

        value = details.get(field, "not specified")

        if value.strip().lower() in [
            "not specified",
            "none specified",
            "none",
            "unknown",
            "not available"
        ]:

            warnings.append(
                f"{field.title()} is not specified."
            )

    # Date extraction
    effective_date = details.get("effective date")
    expiry_date = details.get("expiry date")
    duration = details.get("contract duration")

    date_formats = [
        "%d %B %Y",
        "%d %b %Y",
        "%d-%m-%Y",
        "%d/%m/%Y"
    ]

    start_date = None
    end_date = None

    # Parse effective date
    if effective_date:

        for fmt in date_formats:

            try:
                start_date = datetime.strptime(
                    effective_date.strip(), fmt
                )

                break

            except ValueError:
                continue

    # Parse expiry date
    if expiry_date:

        for fmt in date_formats:

            try:
                end_date = datetime.strptime(
                    expiry_date.strip(), fmt
                )

                break

            except ValueError:
                continue

    # Check date order
    if start_date and end_date:

        if end_date <= start_date:

            warnings.append(
                "Expiry date is not later than effective date."
            )

    # Compare stated duration with dates
    if start_date and end_date and duration:

        match = re.search(
            r"(\d+)\s*(months?|years?)",
            duration.lower()
        )

        if match:

            stated_number = int(match.group(1))
            unit = match.group(2)

            if unit.startswith("year"):
                stated_months = stated_number * 12
            else:
                stated_months = stated_number

            actual_months = (
                (end_date.year - start_date.year) * 12
                + end_date.month - start_date.month
            )

            if actual_months != stated_months:

                warnings.append(
                    f"Contract duration mismatch: the dates indicate "
                    f"{actual_months} months, but the stated duration "
                    f"is {stated_months} months. Please verify "
                    f"the original contract."
                )

    return warnings

# ============================================================
# MISSING INFORMATION DETECTION
# ============================================================

def detect_missing_information(pages):

    import json

    # Combine document text with physical page numbers
    full_text = ""

    for page in pages:

        full_text += f"""
        --- PDF PAGE {page['page']} ---

        {page['text']}

        """

    prompt = f"""
    You are a Contract Completeness Analysis Assistant.

    Your task is to identify ONLY genuinely missing or incomplete
    information in the supplied contract.

    The contract may be of any type.

    IMPORTANT DISTINCTION:

    Missing information is NOT the same as:
    - A potentially risky clause.
    - An ambiguous clause.
    - An unfavorable contractual condition.
    - An existing obligation.
    - A clause that could be written more clearly.

    ONLY report the following:

    1. Referenced documents, schedules, annexures or policies
       that are mentioned but are not included in the supplied document.

    2. Blank or incomplete signature fields.

    3. Missing names, dates, amounts or other details where
       the contract explicitly requires them.

    4. Missing information explicitly promised or required
       elsewhere in the contract.

    5. Incomplete fields or placeholders that have not been filled.

    STRICT RULES:

    - Do not invent missing information.
    - Do not recommend adding clauses merely because they are
      commonly found in other contracts.
    - Do not report existing clauses as missing.
    - Do not report confidentiality, indemnity, termination,
      intellectual property or dispute resolution clauses
      as missing if they already exist.
    - Do not report potential legal risks.
    - Do not treat an ambiguous clause as missing information.
    - If no genuine missing information is found, return
      an empty findings array.
    - Use the physical PDF page number.
    - Do not provide legal conclusions.

    For each finding, provide:
    - issue
    - category
    - explanation
    - supporting_evidence
    - suggested_action
    - page

    CONTRACT:

    {full_text}
    """

    schema = {

        "type": "object",

        "properties": {

            "findings": {

                "type": "array",

                "items": {

                    "type": "object",

                    "properties": {

                        "issue": {
                            "type": "string"
                        },

                        "category": {
                            "type": "string"
                        },

                        "explanation": {
                            "type": "string"
                        },

                        "supporting_evidence": {
                            "type": "string"
                        },

                        "suggested_action": {
                            "type": "string"
                        },

                        "page": {
                            "type": "integer"
                        }

                    },

                    "required": [
                        "issue",
                        "category",
                        "explanation",
                        "supporting_evidence",
                        "suggested_action",
                        "page"
                    ]

                }

            }

        },

        "required": ["findings"]

    }

    response = generate_response(
        prompt,
        json_mode=schema
    )

    try:

        result = json.loads(response)

    except json.JSONDecodeError as e:

        print("Missing information JSON parsing failed:", e)
        print("Raw response:", response)

        raise ValueError(
            "Llama returned invalid JSON during missing "
            "information detection."
        )

    return result

# ============================================================
# STAGE 1: PYTHON-BASED MISSING INFORMATION DETECTION
# ============================================================

def detect_missing_candidates(pages):

    import re

    candidates = []

    patterns = {

        "Explicitly Missing Attachment": (
            r"(?i).{0,150}"
            r"(?:not attached|not included|not provided|"
            r"has not been attached|has not been provided)"
            r".{0,150}"
        ),

        "Unfilled Placeholder": (
            r"\[(?:INSERT|ENTER|SPECIFY|PROVIDE|"
            r"NAME|DATE|AMOUNT|ADDRESS)[^\]]*\]"
        ),

        "Blank Signature Field": (
            r"(?i)(?:signature|signed\s+by|date)"
            r"\s*:\s*_{2,}"
        ),

        "Blank Signature Date": (
            r"(?i)date\s*:\s*_{2,}"
        ),

        "Referenced External Document": (
            r"(?i)(?:copy of the|a copy of the|"
            r"separate|attached)\s+"
            r"(?:leave policy|company policy|HR policy|"
            r"employee handbook|schedule|annexure|appendix)"
        )

    }

    for page_data in pages:

        page_number = page_data["page"]

        text = page_data["text"]

        for category, pattern in patterns.items():

            matches = re.finditer(
                pattern,
                text
            )

            for match in matches:

                evidence = match.group(0).strip()

                candidates.append({

                    "category": category,

                    "page": page_number,

                    "supporting_evidence": evidence

                })

    return candidates


# ============================================================
# REMOVE EXACT DUPLICATES
# ============================================================

def deduplicate_missing_candidates(candidates):

    unique_candidates = []

    seen = set()

    for candidate in candidates:

        key = (
            candidate["category"],
            candidate["page"],
            candidate["supporting_evidence"].lower()
        )

        if key not in seen:

            seen.add(key)

            unique_candidates.append(candidate)

    return unique_candidates

# ============================================================
# REMOVE DUPLICATE MISSING INFORMATION CANDIDATES
# ============================================================

def deduplicate_missing_candidates(candidates):

    unique_candidates = []

    seen = set()

    for candidate in candidates:

        key = (
            candidate["category"],
            candidate["page"],
            candidate["supporting_evidence"][:100].lower()
        )

        if key not in seen:

            seen.add(key)

            unique_candidates.append(candidate)

    return unique_candidates

# ============================================================
# FILTER REDUNDANT MISSING INFORMATION
# ============================================================

def filter_missing_candidates(candidates):

    filtered = []

    has_explicit_attachment = {}

    # Identify pages with explicitly missing attachments
    for candidate in candidates:

        if candidate["category"] == "Explicitly Missing Attachment":

            has_explicit_attachment[candidate["page"]] = True

    for candidate in candidates:

        category = candidate["category"]
        page = candidate["page"]

        # Skip generic document references if the same page
        # already contains an explicit missing-attachment statement
        if (
            category == "Referenced External Document"
            and has_explicit_attachment.get(page, False)
        ):
            continue

        filtered.append(candidate)

    return filtered

# ============================================================
# STAGE 2: AI VERIFICATION OF MISSING INFORMATION
# ============================================================

def verify_missing_candidates(candidates):

    import json

    if not candidates:
        return {"findings": []}

    all_findings = []

    batch_size = 2

    for start in range(0, len(candidates), batch_size):

        batch = candidates[start:start + batch_size]

        candidate_text = ""

        for i, candidate in enumerate(batch, start=1):

            candidate_text += f"""
Finding {i}

Category: {candidate['category']}
PDF Page: {candidate['page']}
Original Evidence: {candidate['supporting_evidence']}
"""

        prompt = f"""
You are a Contract Completeness Verification Assistant.

Examine the supplied candidates and determine whether
they indicate genuinely missing or incomplete information.

IMPORTANT CLASSIFICATION RULES:

1. Confirmed Missing:
   The contract explicitly states that a referenced document
   or attachment is not included.

2. Potentially Missing:
   A document is referenced, but its presence cannot be
   confirmed from the supplied contract.

3. Incomplete:
   A required field, date or signature field appears blank.

4. Not Missing:
   The candidate does not indicate missing or incomplete
   information.

Do not classify ordinary contractual obligations as missing.
Do not identify potential legal risks.
Do not invent missing information.
Use only the supplied evidence.
Preserve the original page number and evidence.
Do not change the meaning of the evidence.

IMPORTANT RULES FOR BLANK SIGNATURE FIELDS:

1. A blank signature or date field indicates incomplete information.
2. Do not claim that a signed document is missing.
3. Do not assume that the agreement is unsigned.
4. Describe exactly which field is blank.
5. Recommend verifying the signing status or completing the field.
6. Only conclude that a signed document is missing if the contract explicitly supports that conclusion.

SPECIAL RULES FOR BLANK SIGNATURE DATES:

1. A blank date field means the field exists but has not been completed.
2. Never say that the date field is not included.
3. Explain that the signing date has not been entered.
4. Do not assume that the contract is unsigned.
5. Suggested Action must never be empty or "None".
6. Recommend verifying the signing date and completing it if applicable.

Example:

Evidence: Date: ______________

Status: Incomplete

Explanation:
The date field in the signature section is blank.
The signing date has not been entered.

Suggested Action:
Verify the signing date and complete the field if applicable.

CANDIDATES:

{candidate_text}

Return JSON using this structure:

{{
    "findings": [
        {{
            "issue": "string",
            "status": "Confirmed Missing, Potentially Missing, Incomplete, or Not Missing",
            "category": "string",
            "explanation": "string",
            "supporting_evidence": "string",
            "suggested_action": "string",
            "page": 1
        }}
    ]
}}
"""

        schema = {

            "type": "object",

            "properties": {

                "findings": {

                    "type": "array",

                    "items": {

                        "type": "object",

                        "properties": {

                            "issue": {"type": "string"},

                            "status": {
                                "type": "string",
                                "enum": [
                                    "Confirmed Missing",
                                    "Potentially Missing",
                                    "Incomplete",
                                    "Not Missing"
                                ]
                            },

                            "category": {"type": "string"},

                            "explanation": {"type": "string"},

                            "supporting_evidence": {"type": "string"},

                            "suggested_action": {"type": "string"},

                            "page": {"type": "integer"}

                        },

                        "required": [
                            "issue",
                            "status",
                            "category",
                            "explanation",
                            "supporting_evidence",
                            "suggested_action",
                            "page"
                        ]

                    }

                }

            },

            "required": ["findings"]

        }

        print(
            f"Verifying missing information batch "
            f"{start // batch_size + 1}..."
        )

        response = generate_response(
            prompt,
            json_mode=schema
        )

        try:

            result = json.loads(response)

            batch_findings = result.get("findings", [])

            for finding in batch_findings:

                category = finding.get("category", "").lower()

                if category == "blank signature date":

                    finding["explanation"] = (
                        "The date field in the signature section is present "
                         "but blank. The signing date has not been entered."
                    )

                    finding["suggested_action"] = (
                     "Verify the signing date and complete the field "
                     "if applicable."
                    )

                    finding["status"] = "Incomplete"

                all_findings.append(finding)

        except json.JSONDecodeError as e:

            print("JSON parsing failed:", e)
            print("Raw response:", response)

            raise ValueError(
                "Llama returned invalid JSON during verification."
            )

    return {"findings": all_findings}