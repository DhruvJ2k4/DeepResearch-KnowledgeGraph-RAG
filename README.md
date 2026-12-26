# From a command line to a document search app

This early prototype took PDFs, built a graph of the ideas in them and used it to answer questions. It became [KnowledgeGraph-RAG](https://github.com/DhruvJ2k4/KnowledgeGraph-RAG), which adds a web interface and accounts.

**[Walk through a two-sentence document](https://dhruvj2k4.github.io/sketches/research/)** · [Try the later search interface](https://dhruvj2k4.github.io/work/ai-systems/)

The first sentence describes a tuner. The second gives the frequency of a string. One shared entity connects the two. The interactive example shows the intermediate steps with a fixed sample.

## Follow the original pipeline

<a href="https://dhruvj2k4.github.io/sketches/research/"><img width="275" src=".github/readme/research.png" alt="A folder containing PDF excerpts and graph links"></a>

1. [Read and split the source PDFs](modules/data_loader.py).
2. [Extract entities](modules/JSON_NER.py) and [build the graph](modules/KnowledgeGraph.py).
3. [Combine the search paths](modules/agent.py).

This snapshot references a local `config.py`. For a development setup, use the [successor project](https://github.com/DhruvJ2k4/KnowledgeGraph-RAG#run-it) with a dedicated empty graph database.
