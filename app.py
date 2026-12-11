import streamlit as st

import contract_engine

from contract_engine import rag_pipeline

from contract_engine import (
    process_document,
    create_chunks,
    create_vector_store,
    rag_pipeline,
    summarize_contract,
    extract_clauses,
    detect_risk_candidates,
    verify_risk_candidates,
    prepare_candidates_for_analysis,
    analyze_risk_candidates,
    validate_ai_findings,
    generate_risk_report,
    extract_key_information,
    validate_key_information,
    detect_missing_candidates,
    deduplicate_missing_candidates,
    filter_missing_candidates,
    verify_missing_candidates
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Contract Analyzer",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

DEFAULT_STATE = {
    "processed": False,
    "pages": None,
    "chunks": None,
    "index": None,
    "clauses": None,
    "summary": None,
    "key_information": None,
    "warnings": None,
    "uploaded_filename": None,
    "missing_information": None,
    "chat_history": [],
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📄 AI-Powered Contract Analyzer")

st.markdown(
    """
    Upload a contract to analyze its content using
    local AI and Retrieval-Augmented Generation (RAG).

    Features:
    - Contract summarization
    - Important clause extraction
    - Risk identification
    - Evidence verification
    - Contract question answering
    """
)

st.divider()


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

st.subheader("Upload Your Contract")

uploaded_file = st.file_uploader(
    "Choose a PDF or DOCX file",
    type=["pdf", "docx"]
)


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("🚀 Analyze Contract", type="primary"):

        try:

            # Clear previous document data
            st.session_state.processed = False
            st.session_state.pages = None
            st.session_state.chunks = None
            st.session_state.index = None
            st.session_state.clauses = None
            st.session_state.summary = None

            with st.spinner("Extracting document text..."):

                pages = process_document(
                    uploaded_file.getvalue(),
                    uploaded_file.name
                )

            if not pages:
                raise ValueError(
                    "No text could be extracted."
                )

            with st.spinner("Creating text chunks..."):

                chunks = create_chunks(pages)

            if not chunks:
                raise ValueError(
                    "No text chunks were generated."
                )

            with st.spinner("Generating embeddings and FAISS index..."):

                index, chunks = create_vector_store(chunks)

            # Save document information
            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.index = index

            st.session_state.uploaded_filename = uploaded_file.name
            st.session_state.processed = True

            st.success("Contract processed successfully!")

        except Exception as e:

            st.session_state.processed = False

            st.error(
                f"Document processing failed: {str(e)}"
            )


# --------------------------------------------------
# DISPLAY RESULTS ONLY AFTER PROCESSING
# --------------------------------------------------

if not st.session_state.processed:

    st.info(
        "Upload a contract and click Analyze Contract "
        "to begin."
    )

    st.stop()


# --------------------------------------------------
# DOCUMENT INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Document Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Pages",
        len(st.session_state.pages)
    )

with col2:

    st.metric(
        "Total Chunks",
        len(st.session_state.chunks)
    )

with col3:

    st.metric(
        "Embedding Dimensions",
        st.session_state.index.d
    )


# --------------------------------------------------
# APPLICATION TABS
# --------------------------------------------------

st.divider()

tab1, tab2, tab3, tab4, tab5, tab6, tab7= st.tabs([
    "📊 Dashboard",
    "📄 Contract Summary",
    "📑 Clause Extraction",
    "⚠️ Risk Analysis",
    "🔑 Key Information",
    "❗ Missing Information",
    "🤖Contract Chatbot"
])


# --------------------------------------------------
# TAB 1: DASHBOARD
# --------------------------------------------------

with tab1:

    st.subheader("Contract Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Pages",
            len(st.session_state.pages)
        )

    with col2:

        st.metric(
            "Text Chunks",
            len(st.session_state.chunks)
        )

    with col3:

        st.metric(
            "Embedding Dimensions",
            st.session_state.index.d
        )

    st.success(
        f"Currently analyzing: "
        f"{st.session_state.uploaded_filename}"
    )

    st.info(
        "Your contract has been processed and is ready "
        "for further analysis."
    )


# --------------------------------------------------
# TAB 2: CONTRACT SUMMARY
# --------------------------------------------------

with tab2:

    st.subheader("Contract Summary")

    if st.button("Generate Contract Summary"):

        try:

            with st.spinner(
                "Llama is analyzing your contract..."
            ):

                summary = summarize_contract(
                    st.session_state.pages
                )

                st.session_state.summary = summary

        except Exception as e:

            st.error(
                f"Summary generation failed: {str(e)}"
            )

    if st.session_state.summary is not None:

        st.markdown(
            st.session_state.summary
        )


# --------------------------------------------------
# TAB 3: CLAUSE EXTRACTION
# --------------------------------------------------

with tab3:

    st.subheader("Important Contract Clauses")

    st.write(
        "Extract important clauses from your uploaded contract."
    )

    if st.button("Extract Contract Clauses"):

        st.session_state.clauses = None

        try:

            with st.spinner(
                "Llama is extracting contract clauses..."
            ):

                result = extract_clauses(
                    st.session_state.pages
                )

                st.session_state.clauses = result

        except Exception as e:

            st.error(
                f"Clause extraction failed: {str(e)}"
            )

    result = st.session_state.clauses

    if result is not None:

        if isinstance(result, dict):

            contract_type = result.get(
                "contract_type",
                "Unknown"
            )

            clauses = result.get(
                "clauses",
                []
            )

        elif isinstance(result, list):

            contract_type = "Not identified"
            clauses = result

        else:

            st.error(
                "Unexpected clause output format."
            )

            st.write("Actual output:", result)

            contract_type = "Unknown"
            clauses = []

        st.success(
            f"Contract Type: {contract_type}"
        )

        st.write(
            f"Total clauses extracted: {len(clauses)}"
        )

        for i, clause in enumerate(clauses, start=1):

            if not isinstance(clause, dict):
                continue

            clause_name = clause.get(
                "clause_name",
                f"Clause {i}"
            )

            clause_number = clause.get(
                "clause_number",
                "Not specified"
            )

            with st.expander(
                f"{clause_name} ({clause_number})"
            ):

                st.write(
                    "**PDF Page:**",
                    clause.get("page", "Not specified")
                )

                st.write("**Original Clause:**")

                st.write(
                    clause.get(
                        "original_text",
                        "Not available"
                    )
                )

                st.write("**Explanation:**")

                st.write(
                    clause.get(
                        "concise_explanation",
                        "Not available"
                    )
                )

                st.write("**Key Points:**")

                for point in clause.get(
                    "key_points",
                    []
                ):

                    st.markdown(f"- {point}")


# --------------------------------------------------
# TAB 4: RISK ANALYSIS
# --------------------------------------------------

with tab4:

    st.subheader("Contract Risk Analysis")

    st.write(
        "Identify potentially concerning clauses "
        "and review their supporting evidence."
    )

    if st.button("Analyze Contract Risks"):

        try:

            with st.spinner(
                "Detecting potential contract risks..."
            ):

                candidates = detect_risk_candidates(
                    st.session_state.pages
                )
                print("1. Detected candidates:", len(candidates))

                verified_candidates = verify_risk_candidates(
                    candidates,
                    st.session_state.pages
                )
                print("\n===== ORIGINAL PYTHON EVIDENCE =====")

                for candidate in verified_candidates:
                     print("Issue:", candidate.get("issue_title"))
                     print("Page:", candidate.get("page"))
                     print("Quote:", candidate.get("supporting_quote"))

                print("====================================")
                print("2. Verified candidates:", len(verified_candidates))

                analysis_candidates = prepare_candidates_for_analysis(
                    verified_candidates
                )
                print("3. Candidates sent to AI:", len(analysis_candidates))


            with st.spinner(
                "Llama is evaluating potential risks..."
            ):

                risk_results = analyze_risk_candidates(
                    analysis_candidates
                )
                print("4. AI findings:", len(risk_results.get("findings", [])))

            validated_findings = validate_ai_findings(
                risk_results["findings"],
                verified_candidates
            )
            print("5. Validated findings:", len(validated_findings))
            risk_report = generate_risk_report(
                validated_findings
            )

            st.session_state.risk_report = risk_report

        except Exception as e:

            st.error(
                f"Risk analysis failed: {str(e)}"
            )

    if "risk_report" in st.session_state:

        report = st.session_state.risk_report

        st.divider()

        st.metric(
            "Total Risk Findings",
            report["total_findings"]
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "High",
                report["severity_summary"]["High"]
            )

        with col2:

            st.metric(
                "Medium",
                report["severity_summary"]["Medium"]
            )

        with col3:

            st.metric(
                "Low",
                report["severity_summary"]["Low"]
            )

        st.divider()

        for i, finding in enumerate(
            report["findings"],
            start=1
        ):

            severity = finding["severity"]

            with st.expander(
                f"{i}. {finding['issue_title']} "
                f"({severity})"
            ):

                st.write(
                    "**Category:**",
                    finding["risk_category"]
                )

                st.write(
                    "**Clause:**",
                    finding["clause_number"]
                )

                st.write(
                    "**PDF Page:**",
                    finding["page"]
                )

                st.write("**Explanation:**")

                st.write(
                    finding["explanation"]
                )

                st.write("**Supporting Evidence:**")

                st.info(
                    finding["supporting_quote"]
                )

                st.write("**Suggested Clarification:**")

                st.write(
                    finding["suggested_clarification"]
                )
# ==========================================
# TAB 5: KEY INFORMATION
# ==========================================

with tab5:

    st.header("Key Contract Information")

    st.write(
        "Extract important information from the uploaded contract."
    )

    if st.button("Extract Key Information"):

        with st.spinner("Analysing contract..."):

            try:

                # Extract information
                key_information = extract_key_information(
                    st.session_state.pages
                )

                # Validate extracted information
                validation_warnings = validate_key_information(
                    key_information
                )

                # Save results
                st.session_state.key_information = key_information
                st.session_state.key_information_warnings = validation_warnings

                st.success("Information extracted successfully!")

            except Exception as e:

                st.error(f"Extraction failed: {e}")

    # Display extracted information
    key_information = st.session_state.get(
        "key_information"
    )

    validation_warnings = st.session_state.get(
        "key_information_warnings", []
    )

    if key_information:

        # Contract type
        st.subheader("Contract Type")

        st.info(
            key_information.get("contract_type", "Unknown")
        )

        # Parties
        st.subheader("Parties Involved")

        parties = key_information.get("parties", [])

        if parties:

            st.dataframe(
                parties,
                use_container_width=True,
                hide_index=True
            )

        # Important details
        st.subheader("Important Contract Details")

        details = key_information.get("details", [])

        if details:

            st.dataframe(
                details,
                use_container_width=True,
                hide_index=True
            )

        # Validation warnings
        st.subheader("Information Validation")

        if validation_warnings:

            st.warning(
                f"{len(validation_warnings)} issue(s) "
                "require manual verification."
            )

            for warning in validation_warnings:

                st.write(f"⚠️ {warning}")

        else:

            st.success(
                "No validation issues detected."
            )

    else:

        st.info(
            "Click 'Extract Key Information' to begin."
        )

# ==========================================
# TAB 6: MISSING INFORMATION
# ==========================================

with tab6:

    st.header("Missing Information Detection")

    st.write(
        "Identify missing attachments, incomplete fields "
        "and potentially unavailable contract information."
    )

    if st.button("Detect Missing Information"):

        with st.spinner("Checking contract completeness..."):

            try:

                # Stage 1: Python detection
                candidates = detect_missing_candidates(
                    st.session_state.pages
                )

                # Stage 2: Remove exact duplicates
                unique_candidates = deduplicate_missing_candidates(
                    candidates
                )

                # Stage 3: Remove redundant candidates
                filtered_candidates = filter_missing_candidates(
                    unique_candidates
                )

                # Stage 4: Llama verification
                missing_results = verify_missing_candidates(
                    filtered_candidates
                )

                # Save results
                st.session_state.missing_information = missing_results

                st.success(
                    "Missing information analysis completed!"
                )

            except Exception as e:

                st.error(
                    f"Missing information analysis failed: {e}"
                )

    # Display results
    missing_results = st.session_state.missing_information

    if missing_results is not None:

        findings = missing_results.get("findings", [])

        # Count classifications
        confirmed = sum(
            1 for f in findings
            if f.get("status") == "Confirmed Missing"
        )

        potential = sum(
            1 for f in findings
            if f.get("status") == "Potentially Missing"
        )

        incomplete = sum(
            1 for f in findings
            if f.get("status") == "Incomplete"
        )

        # Metrics
        st.subheader("Completeness Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Findings", len(findings))
        col2.metric("Confirmed Missing", confirmed)
        col3.metric("Potentially Missing", potential)
        col4.metric("Incomplete", incomplete)

        st.divider()

        if findings:

            st.subheader("Detailed Findings")

            for i, finding in enumerate(findings, start=1):

                status = finding.get("status", "Unknown")

                if status == "Confirmed Missing":
                    icon = "🔴"

                elif status == "Potentially Missing":
                    icon = "🟠"

                elif status == "Incomplete":
                    icon = "🟡"

                else:
                    icon = "⚪"

                with st.expander(
                    f"{icon} {i}. {finding.get('issue', 'Unknown')}"
                    f" — {status}"
                ):

                    st.write(
                        "**Category:**",
                        finding.get("category", "Unknown")
                    )

                    st.write(
                        "**PDF Page:**",
                        finding.get("page", "Unknown")
                    )

                    st.write("**Explanation:**")

                    st.write(
                        finding.get("explanation", "")
                    )

                    st.write("**Supporting Evidence:**")

                    st.info(
                        finding.get("supporting_evidence", "")
                    )

                    st.write("**Suggested Action:**")

                    st.write(
                        finding.get("suggested_action", "")
                    )

        else:

            st.success(
                "No missing or incomplete information was detected."
            )

    else:

        st.info(
            "Click 'Detect Missing Information' to analyse the contract."
        )

with tab7:

    st.header("🤖 Contract Chatbot")

    st.write(
        "Ask questions about your uploaded contract. "
        "The chatbot will answer using the contract content."
    )

    # Clear conversation
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    # Display previous messages
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input("Ask something about your contract...")

    if question:

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Analysing your contract..."):

                try:

                    result = rag_pipeline(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        chat_history=st.session_state.chat_history
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    # Display sources
                    if sources:

                        with st.expander("📄 View supporting contract pages"):

                            for source in sources:

                                st.write(
                                    f"**PDF Page:** {source['page']}"
                                )

                                st.write(source["text"])

                                st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(f"Chatbot error: {e}")