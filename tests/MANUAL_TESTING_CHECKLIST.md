# Manual RAG quality checklist

Use the Streamlit app with `documents/sample.pdf` indexed. Compare each answer with the cited page text in the PDF; do not treat a fluent answer as proof that it is correct.

## Grounded questions

- [ ] Ask: “How many annual leave days does an eligible full-time employee receive?” Confirm the answer says **18 working days per completed calendar year** and cites the annual leave policy page (PDF page 3; the FAQ on page 6 may also be retrieved).
- [ ] Ask: “How far in advance should annual leave be requested?” Confirm the answer says **5 working days in advance where possible** and cites page 3.
- [ ] Ask: “How many casual leave days are available?” Confirm the answer says **6 working days per calendar year** and cites page 3.
- [ ] Ask: “What is the sick leave entitlement and when may a certificate be requested?” Confirm **10 working days per calendar year**, notification to the manager on day one, and that a certificate may be requested for absence over **2 consecutive working days**, citing page 3.
- [ ] Ask: “Does the company provide free meals?” Confirm the answer says the document does not provide that information. Check that it does not invent a benefit. The prompt requests the exact unavailable-answer sentence, but also record any paraphrase for answer-quality review.

## Sources and session behavior

- [ ] Check every displayed PDF name and page number against the source PDF. Pages use the loader’s 1-based numbering.
- [ ] Ask several questions in one chat session. Confirm earlier turns remain visible and each answer keeps its own source references.
- [ ] Upload a different PDF, click **Process and Index PDF**, and confirm the filename, progress status, success message, and later citations use that PDF.
- [ ] Ask another question after indexing. Confirm the PDF is not reprocessed during the question turn.
- [ ] Try an invalid or unreadable PDF and confirm the app shows a clear error without losing prior chat history.

## Functional correctness and answer quality

**Functional correctness** checks whether the software follows its contract: inputs are validated, PDFs are indexed only after the button is clicked, chat calls the RAG backend, errors are handled, messages persist, and source/page metadata is displayed correctly.

**Answer quality** checks whether the generated answer is accurate, complete, relevant, and supported by the cited PDF text. A pipeline can be functionally correct while returning a vague, incomplete, or incorrectly grounded answer; judge answer quality by comparing the wording and citations with the source PDF.
