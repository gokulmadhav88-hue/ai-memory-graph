# Live demonstration

The application, Chroma storage, embedding model, and Ollama run on the AWS VM. Neo4j Aura holds the graph. Your laptop opens the page through a private connection.

## Open the application

Keep the EC2 instance running. In Windows PowerShell, run the following, using the current public IPv4 address shown in EC2 if it has changed:

```powershell
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -i "$env:USERPROFILE\.ssh\graphbot-key.pem" -N -L 8501:127.0.0.1:8501 ubuntu@16.192.155.132
```

Leave this window open, then visit **http://127.0.0.1:8501/**. A connected tunnel normally stays blank. If the connection times out, update the SSH port 22 source in graphbot's attached security group to your current public IP with `/32`.

## Show a document and its answer

1. Choose a small text document under **Documents**.
2. Click **Read documents** once. Wait for the completion message.
3. Open your database in **Neo4j Aura → Query** to show the stored graph. The application shows parser and agent outputs, answers and citations; entity graph drawings are kept in Neo4j.
4. Ask a question about the document in the box at the bottom.
5. Keep **Show each step** selected to inspect retrieval, reasoning, and answer checking. Expand a step to see its actual output.
6. Inspect the answer and its source citations. Click **Download this answer report** for an HTML file, or **Download this answer and steps** for its JSON record.

Saved documents remain after closing the browser. Upload the same file with **Replace existing document versions** selected only when you want to re-read and replace that document.

## Example document

```text
The Harbor project is managed by Leena. Leena works for Cedar Labs. Cedar Labs is based in Kozhikode. The Harbor project organizes archived manuals so its team can find information in these documents.
```

Try these questions:

- Who manages the Harbor project?
- Where is Cedar Labs based?
- Which organization employs the Harbor project's manager?
- What is the budget of the Harbor project? (The document does not give a budget.)

This small CPU server can take minutes for a new answer. The application uses qwen2.5:3b and checks evidence before presenting an answer. A saved demonstration is clearly labelled; it is a previous real answer, rather than a new live run.

## Data and running costs

Source files are at `/home/ubuntu/working_project` on the VM. Persistent Docker volumes store Chroma data, model files, and saved reports on its EBS disk. Closing PowerShell ends your private connection but does not stop the VM or its charges against AWS credits. Stopping EC2 stops compute billing; persistent disks can still incur storage charges, and the public IP can change when the VM starts again.

The current demonstration uses one configured workspace. It is not a public multi-user service. Web search is disabled until a search-provider key is configured. The 199-question benchmark is hidden for this demonstration.
