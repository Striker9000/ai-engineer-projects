# Hallucination and grounding
A hallucination is output that sounds confident but is not supported by the facts, such as an invented price, policy, citation or quote.

Grounding reduces hallucination by giving the model source text and instructing it to answer only from that text. Requiring a citation for each claim makes unsupported claims easy to spot. Telling the model it may say "I don't know" also helps, because otherwise it tends to guess.

Citations can be fabricated too. A reliable system verifies them: it checks that each quoted passage really exists in the cited source and that the passage actually supports the claim. This check can be done partly with plain string matching and partly with a second model acting as a judge.
