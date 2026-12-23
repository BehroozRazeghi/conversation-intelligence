from conversation_intelligence.extract import extract, extract_llm, extract_rules, extractive_summary, render, verify_evidence
from conversation_intelligence.formats import to_markdown, to_search_records
from conversation_intelligence.privacy import private_topic_counts, redact


def find(transcript, phrase):
    return next(i for i, t in enumerate(transcript.turns) if phrase in t.text)


def test_rules_find_decision_actions_and_owner(transcript):
    record = extract_rules(transcript)
    assert any('web only on Thursday' in d.text for d in record.decisions)
    fix = next(a for a in record.action_items if 'address form bug' in a.task)
    assert fix.owner == 'Tom' and 'Wednesday' in fix.due
    assert any(a.owner == 'Priya' and a.due and 'Friday' in a.due for a in record.action_items)
    assert any('gateway contract' in q.text for q in record.open_questions)
    for item in record.decisions + record.action_items + record.open_questions:
        assert item.evidence and item.evidence[0].quote in transcript.turns[item.evidence[0].turn].text
    assert record.backend == 'rules' and record.summary


def test_extractive_summary_respects_budget_and_order(transcript):
    summary, turns = extractive_summary(transcript, max_words=60)
    assert 0 < len(summary.split()) <= 70 and turns == sorted(turns)


def test_llm_items_need_a_verifiable_quote(transcript, fake_llm):
    ship, fix = find(transcript, "Let's go with web only"), find(transcript, "I'll fix the address form bug")
    reply = {'summary': 'The team agreed to ship the web checkout first.',
             'decisions': [{'text': 'Ship the web checkout on Thursday; mobile follows later.',
                            'evidence': [{'turn': ship + 1, 'quote': "Let's go with web only on Thursday"}]},      # off by one: corrected
                           {'text': 'Hire two more engineers.', 'evidence': [{'turn': 2, 'quote': 'we will hire two more engineers'}]}],
             'action_items': [{'task': 'Fix the address form bug', 'owner': 'tom', 'due': 'Wednesday',
                               'evidence': [{'turn': fix, 'quote': "I'll fix the address form bug by Wednesday"}]},
                              {'task': 'Book a room', 'owner': 'Alex', 'due': None, 'evidence': [{'turn': 0, 'quote': "let's get started"}]}],
             'open_questions': []}
    repair = {'items': [{'id': 1, 'evidence': []}]}
    llm = fake_llm(reply, repair)
    record = extract_llm(transcript, llm)
    assert [d.text for d in record.decisions] == ['Ship the web checkout on Thursday; mobile follows later.']
    assert record.decisions[0].evidence[0].turn == ship and record.decisions[0].evidence[0].speaker == 'Maya'
    assert record.dropped == 1 and len(llm.calls) == 2 and 'Hire two more engineers' in llm.calls[1][1]
    owners = {a.task: a.owner for a in record.action_items}
    assert owners == {'Fix the address form bug': 'Tom', 'Book a room': None}       # unknown owner is not invented
    assert record.usage['calls'] == 2 and record.backend == 'fake'


def test_repair_round_can_rescue_an_item(transcript, fake_llm):
    ship = find(transcript, "Let's go with web only")
    reply = {'summary': 's', 'decisions': [{'text': 'Web ships first.', 'evidence': [{'turn': ship, 'quote': 'we decided to ship the web first'}]}],
             'action_items': [], 'open_questions': []}
    repair = {'items': [{'id': 0, 'evidence': [{'turn': ship, 'quote': 'Then we ship web first.'}]}]}
    record = extract_llm(transcript, fake_llm(reply, repair))
    assert len(record.decisions) == 1 and record.dropped == 0


def test_long_transcripts_are_processed_in_parts_and_merged(transcript, fake_llm):
    def part(system, user):
        first = int(user.split('\n[')[1].split(']')[0])
        text = transcript.turns[first].text
        return {'summary': f'part from {first}', 'decisions': [{'text': f'd{first}', 'evidence': [{'turn': first, 'quote': text[:40]}]}],
                'action_items': [], 'open_questions': []}
    calls = {'n': 0}

    def reply(system, user):
        calls['n'] += 1
        if 'Candidates:' in user:
            return {'summary': 'whole meeting', 'keep': [0]}
        return part(system, user)
    record = extract_llm(transcript, fake_llm(reply), max_chars=700)
    assert record.summary == 'whole meeting' and len(record.decisions) == 1 and calls['n'] >= 3


def test_verify_evidence_rejects_out_of_range_and_paraphrase(transcript):
    assert verify_evidence(transcript, [{'turn': 999, 'quote': 'Then we ship web first.'}]) == []
    assert verify_evidence(transcript, [{'turn': 3, 'quote': 'the web version ships before mobile'}]) == []
    assert verify_evidence(transcript, [{'turn': 'x', 'quote': 'Then we ship web first.'}]) == []


def test_auto_backend_falls_back_to_rules_without_credentials(transcript, monkeypatch, tmp_path):
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('CONVO_OPENAI_MODEL', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_CONFIG_DIR', str(tmp_path))
    assert extract(transcript, 'auto').backend == 'rules'


def test_render_and_exports(transcript):
    record = extract_rules(transcript)
    assert render(transcript, 0, 2).splitlines()[1].startswith('[1] Tom (')
    minutes = to_markdown(transcript, record, 'Product sync')
    assert '## Action items' in minutes and '(owner: Tom)' in minutes and '## Transcript' in minutes
    records = to_search_records('m1', 'Product sync', transcript, record)
    assert records[0]['id'].startswith('m1') and all(r['text'] for r in records)


def test_redaction_masks_identifiers_and_keeps_structure(transcript):
    clean, counts = redact(transcript)
    assert counts == {'EMAIL': 1} and '[EMAIL]' in clean.text() and 'tom.berger@example.com' not in clean.text()
    assert len(clean.turns) == len(transcript.turns)


def test_private_topic_counts_bound_and_report_epsilon(transcript):
    result = private_topic_counts([transcript] * 5, {'checkout': ['checkout'], 'outage': ['outage', 'certificate'], 'hiring': ['hire']},
                                  epsilon=2.0, max_topics=2)
    assert set(result['counts']) == {'checkout', 'outage', 'hiring'} and result['epsilon'] <= 2.0 and result['sensitivity'] == 2
    assert all(v >= 0 for v in result['counts'].values())
