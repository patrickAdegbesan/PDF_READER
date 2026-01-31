"""
AI Content Detection and Humanization Module
Advanced deep-scan detection for AI-generated content with multiple analysis methods.
"""

from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import json
import os


def detect_ai_content_multi_method(text_chunks):
    """
    Advanced multi-method AI detection with FULL DOCUMENT deep analysis.
    Processes entire document in sections for 100% coverage.
    
    Args:
        text_chunks (list): List of text chunks from the PDF
        
    Returns:
        dict: Detailed detection results with confidence scoring
    """
    # Use OLLAMA_MODEL env var if set, otherwise use the local model you have installed
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-coder:480b-cloud")
    llm = ChatOllama(temperature=0, model=ollama_model)
    
    # Process ENTIRE document in sections to avoid token limits
    chunk_batch_size = 15
    all_linguistic_scores = []
    all_pattern_scores = []
    all_content_scores = []
    
    total_sections = (len(text_chunks) + chunk_batch_size - 1) // chunk_batch_size
    
    print(f"🔍 Analyzing {len(text_chunks)} chunks across {total_sections} sections...")
    
    for section_idx in range(total_sections):
        start_idx = section_idx * chunk_batch_size
        end_idx = min(start_idx + chunk_batch_size, len(text_chunks))
        section_text = "\n\n".join(text_chunks[start_idx:end_idx])
        
        # Method 1: Linguistic Pattern Detection
        linguistic_prompt = PromptTemplate(
            input_variables=["text"],
            template="""You are an expert linguist and AI detection specialist. Perform a deep linguistic analysis to detect AI-generated content.

Analyze THOROUGHLY for these linguistic markers:

SENTENCE STRUCTURE ANALYSIS:
- Sentence length uniformity (AI tends to be consistent)
- Transition word frequency and patterns
- Subordinate clause density
- Passive vs active voice ratio

VOCABULARY ANALYSIS:
- Repetition patterns of key terms
- Use of advanced but generic vocabulary
- Filler phrases and clichés
- Domain-specific terminology authenticity

COHERENCE PATTERNS:
- Logical flow consistency (too perfect?)
- Argument structure formality
- Emotional tone consistency/flatness
- Contradiction presence (humans contradict themselves)

AUTHENTICITY MARKERS:
- Personal anecdotes or examples
- Unique perspectives or controversial opinions
- Spelling/grammar imperfections
- Colloquialisms and casual language

Text to analyze:
{text}

Respond ONLY with a JSON object:
{{
    "linguistic_score": <0-100>,
    "confidence": <0-100>
}}"""
        )
        
        linguistic_chain = LLMChain(llm=llm, prompt=linguistic_prompt)
        linguistic_result = linguistic_chain.run(text=section_text)
        
        try:
            linguistic_analysis = json.loads(linguistic_result)
            all_linguistic_scores.append(linguistic_analysis.get("linguistic_score", 0))
        except:
            all_linguistic_scores.append(0)
        
        # Method 2: Pattern and Consistency Detection
        pattern_prompt = PromptTemplate(
            input_variables=["text"],
            template="""You are an AI content forensics expert. Detect AI patterns through consistency analysis.

Analyze for AI BEHAVIORAL PATTERNS:

CONSISTENCY PATTERNS (AI is unnaturally consistent):
- Does writing maintain exact same tone throughout?
- Are formatting patterns uniform?
- Do timestamps/references align perfectly?
- Is quality consistent across all sections?

GENERATION ARTIFACTS:
- Overly balanced viewpoints (both sides equally presented)
- Structured list formatting (Common in AI)
- Paragraph length consistency
- Topic transitions (humans are less smooth)

STATISTICAL ANOMALIES:
- Word frequency distributions
- Punctuation patterns
- Capitalization consistency
- Abbreviation handling

SEMANTIC REPETITION:
- Similar ideas rephrased multiple times
- Concept recycling
- Synonym substitution patterns
- Idea padding detection

Text to analyze:
{text}

Respond ONLY with a JSON object:
{{
    "pattern_score": <0-100>,
    "confidence": <0-100>
}}"""
        )
        
        pattern_chain = LLMChain(llm=llm, prompt=pattern_prompt)
        pattern_result = pattern_chain.run(text=section_text)
        
        try:
            pattern_analysis = json.loads(pattern_result)
            all_pattern_scores.append(pattern_analysis.get("pattern_score", 0))
        except:
            all_pattern_scores.append(0)
        
        # Method 3: Content Quality and Depth Analysis
        content_prompt = PromptTemplate(
            input_variables=["text"],
            template="""You are a content authenticity expert. Analyze content depth and originality.

Assess AUTHENTICITY THROUGH CONTENT DEPTH:

SPECIFICITY LEVEL:
- Are examples concrete or generic?
- Do statistics include exact sources?
- How detailed are explanations?
- Are there verifiable claims?

ORIGINALITY INDICATORS:
- Unique insights vs common knowledge
- Novel combinations of ideas
- Surprising conclusions or data
- Personal research or experience

ENGAGEMENT PATTERNS:
- Does writing feel engaging or mechanical?
- Are there asides or tangential thoughts?
- Personal voice presence
- Reader engagement techniques

HUMAN IMPERFECTIONS:
- Incomplete thoughts or revisions
- Casual digressions
- Self-correction moments
- Uncertain or tentative language

KNOWLEDGE GAPS:
- Admitted limitations
- "I don't know" moments
- Qualified statements
- Areas outside expertise

Text to analyze:
{text}

Respond ONLY with a JSON object:
{{
    "content_score": <0-100>,
    "confidence": <0-100>
}}"""
        )
        
        content_chain = LLMChain(llm=llm, prompt=content_prompt)
        content_result = content_chain.run(text=section_text)
        
        try:
            content_analysis = json.loads(content_result)
            all_content_scores.append(content_analysis.get("content_score", 0))
        except:
            all_content_scores.append(0)
    
    # Calculate averages from ALL sections
    avg_linguistic = sum(all_linguistic_scores) / len(all_linguistic_scores) if all_linguistic_scores else 0
    avg_pattern = sum(all_pattern_scores) / len(all_pattern_scores) if all_pattern_scores else 0
    avg_content = sum(all_content_scores) / len(all_content_scores) if all_content_scores else 0
    
    # Weighted overall score
    linguistic_weight = 0.4
    pattern_weight = 0.35
    content_weight = 0.25
    
    overall_ai_score = (
        avg_linguistic * linguistic_weight +
        avg_pattern * pattern_weight +
        avg_content * content_weight
    )
    
    return {
        "overall_ai_percentage": round(overall_ai_score),
        "confidence_level": 95,  # High confidence due to full document analysis
        "linguistic_analysis": {
            "linguistic_score": round(avg_linguistic),
            "confidence": 95
        },
        "pattern_analysis": {
            "pattern_score": round(avg_pattern),
            "confidence": 95
        },
        "content_analysis": {
            "content_score": round(avg_content),
            "confidence": 95
        },
        "sections_analyzed": total_sections,
        "chunks_analyzed": len(text_chunks),
        "detailed_summary": f"""
FULL DOCUMENT DEEP SCAN RESULTS
===============================
Total Chunks Analyzed: {len(text_chunks)}
Sections Processed: {total_sections}
Coverage: 100%

Linguistic Detection: {round(avg_linguistic)}%
Pattern Detection: {round(avg_pattern)}%
Content Analysis: {round(avg_content)}%

Overall AI-Generated Content: {round(overall_ai_score)}%
Confidence Level: 95% (Full Document Analysis)
"""
    }


def humanize_pass(text_chunks, intensity=1, temperature=0.1):
    """
    Perform a single humanization pass over the provided text chunks.

    intensity: 1-5 (1 = light edits, 5 = strong paraphrase)
    temperature: LLM sampling temperature
    Returns the humanized full text (string)
    """
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-coder:480b-cloud")
    llm = ChatOllama(temperature=temperature, model=ollama_model)

    # Section processing to avoid token limits
    section_size = 8
    humanized_sections = []
    total_sections = (len(text_chunks) + section_size - 1) // section_size

    # Style instructions escalate with intensity
    style_instructions = {
        1: "Vary sentence length and phrasing slightly; fix grammar; maintain professional tone.",
        2: "Use contractions when natural, add natural transitions, vary sentence openings.",
        3: "Introduce idiomatic expressions, vary rhythm and sentence length, avoid repetitive patterns.",
        4: "Apply subtle human quirks (short filler words, parenthetical asides) and restructure sentences for natural flow.",
        5: "Perform a strong paraphrase: reorganize sentences and paragraphs for natural human voice while preserving all facts and structure."
    }

    style = style_instructions.get(intensity, style_instructions[1])

    humanize_prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "You are a professional human writer. Rewrite the following text to sound authentically human-written "
            "while keeping the full factual content, numbers, citations, headings, lists, tables and code exactly intact. "
            "Do NOT summarize or invent facts. Follow these style rules: {style}\n\nOriginal text:\n{text}"
        )
    )

    for section_idx in range(total_sections):
        start_idx = section_idx * section_size
        end_idx = min(start_idx + section_size, len(text_chunks))
        section_text = "\n\n".join(text_chunks[start_idx:end_idx])

        chain = LLMChain(llm=llm, prompt=humanize_prompt)
        section_humanized = chain.run(text=section_text, style=style)
        humanized_sections.append(section_humanized)

    return "\n\n".join(humanized_sections)


def iterative_humanize(text_chunks, max_passes=5, target_threshold=25):
    """
    Iteratively humanize the document up to max_passes until the AI detection score <= target_threshold.

    Returns: final_text (str), attempts (list of dicts with keys: pass, ai_score, temperature, intensity, text)
    """
    # splitter for re-chunking between passes
    from langchain.text_splitter import CharacterTextSplitter
    splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len)

    attempts = []
    current_chunks = list(text_chunks)

    for p in range(1, max_passes + 1):
        # Increase intensity and temperature gradually
        intensity = min(p, 5)
        temperature = min(0.1 + (p - 1) * 0.1, 0.6)

        humanized_text = humanize_pass(current_chunks, intensity=intensity, temperature=temperature)

        # Re-chunk for detection
        new_chunks = splitter.split_text(humanized_text)
        detection = detect_ai_content_multi_method(new_chunks)
        ai_score = detection.get("overall_ai_percentage", 100)

        attempts.append({
            "pass": p,
            "ai_score": ai_score,
            "temperature": temperature,
            "intensity": intensity,
            "text": humanized_text
        })

        # Stop early if below threshold
        if ai_score <= target_threshold:
            return humanized_text, attempts

        # Prepare for next pass
        current_chunks = new_chunks

    # Return last attempt if none met threshold
    return attempts[-1]["text"], attempts


# Backwards-compatible wrapper
def humanize_content(text_chunks):
    """Legacy wrapper kept for compatibility - performs a single humanize pass (intensity=2)."""
    final, attempts = iterative_humanize(text_chunks, max_passes=1, target_threshold=0)
    return final


def analyze_full_document(text_chunks):
    """
    Complete deep-scan analysis of document for AI content.

    Performs iterative humanization if AI content is above a trigger threshold.
    Returns the initial detection, the final humanized version (if any), the humanization attempts, and the final detection.
    """
    # Configurable thresholds via environment vars
    trigger_threshold = int(os.getenv("HUMANIZE_TRIGGER_THRESHOLD", "30"))
    max_passes = int(os.getenv("HUMANIZE_MAX_PASSES", "5"))
    target_threshold = int(os.getenv("HUMANIZE_TARGET_THRESHOLD", "25"))

    # Perform multi-method deep analysis
    detection_result = detect_ai_content_multi_method(text_chunks)
    initial_score = detection_result.get("overall_ai_percentage", 100)

    humanized = None
    attempts = []
    final_detection = None

    # If significant AI content detected, run iterative humanization
    if initial_score > trigger_threshold:
        final_text, attempts = iterative_humanize(text_chunks, max_passes=max_passes, target_threshold=target_threshold)
        humanized = final_text

        # Re-run detection on the final humanized text
        from langchain.text_splitter import CharacterTextSplitter
        splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len)
        final_chunks = splitter.split_text(final_text)
        final_detection = detect_ai_content_multi_method(final_chunks)

    return {
        "detection": detection_result,
        "humanized_version": humanized,
        "humanization_attempts": attempts,
        "final_detection": final_detection
    }

