import markdown
import requests

from typing import Optional
from config import FERMILAB_BASE_URL,  LLM_TEMPERATURE, LLM_TOP_P, LLM_MODEL
from src.utils.logger import get_logger
import json
logger = get_logger(__name__)

class FermilabAPIClient:
    """Client for Argo API interactions"""
    
    def __init__(self):
        self.base_url = FERMILAB_BASE_URL
    
    
    def chat_completion(
        self, 
        question: str, 
        context: str,
        temperature: float = LLM_TEMPERATURE,
        top_p: float = LLM_TOP_P,
        model: str = LLM_MODEL,
        timeout: int = 60,
        base_url: str = FERMILAB_BASE_URL,
        links:list[str]=None,
    ) -> str:
        """Send a chat completion request to Argo API"""
        #print(f"Question is {question} and context length is {len(context.split())}")
        logger.info(f"LLM request received; context length: {len(context.split())} words")

        logger.info(f"Using model {model}")
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system", 
                    "content": "You are a helpful assistant specialized in scientific documentation for the DUNE experiment. Provide succinct answers. If you don't see an answer in the context, preceed your response with 'This answer does not reference Indico nor DUNE DocDB."                
                },
                {
                    "role": "user", 
                    "content": f"Context:\n{context}\n\nQuestion:\n{question}"
                }
            ]
        }

        # if 'ollama' in base_url:
        #     payload['stream'] = True
        # else:
        #     payload['stream']=False
        payload['stream'] = True
    
        response = []
        yield 'STATUS:PROCESSING'
        
        # for VLLM
        try:
            with requests.post(
                base_url,
                json=payload,
                stream=True,
                timeout=(10, timeout),
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[len("data: "):].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if 'content' in chunk['choices'][0]['delta'].keys():
                            content = chunk['choices'][0]['delta'].get('content','')
                        else:
                            content = chunk['choices'][0]['delta'].get('response_content','')
                        yield content
                        response.append(content)

            full_response = ''.join(response)

            no_reference_statement = (
                "This answer does not reference Indico nor DUNE DocDB"
            )

            if links and no_reference_statement.lower() not in full_response.lower():
                sources = [{'url': url} for url in links]
                yield 'SOURCES: ' + json.dumps(sources)

            return full_response
        
        # for Ollama LLM
        # try:
            # import json
            # logger.info(f"Sending request to {base_url}")
            # with requests.post(base_url, json=payload, stream=True, timeout=300) as resp:
                # for line in resp.iter_lines():
                    # if line:
                        # try:
                            # data = json.loads(line.decode("utf-8"))
                            # token = ""
                            # if "message" in data and "content" in data["message"]:
                                # token = data["message"]["content"]
                            # elif "response" in data:
                                # token = data["response"]
                            # if token:
                                # yield token #markdown.markdown(token)
                                # response.append(token)
                        # except Exception as e:
                            # logger.error(e)
                            # continue
           
            # if links:
                # sources = [{'url': url} for url in links]
                # yield f'SOURCES: ' + json.dumps(sources)
            # return ' '.join(response)
            
        except requests.Timeout:
            #logger.error(f"Fermilab API request timed out {question}, {len(context.split())}")
            logger.error(f"Fermilab API request timed out; context length: {len(context.split())} words")
            yield (
                f"[ERROR] Request to Fermilab API timed out "
                f"after {timeout} seconds."
            )
        except requests.RequestException as e:
            logger.error(f"Fermilab API request failed: {e}")
            yield "[ERROR] Failed to get response from Fermilab API."
        
        except Exception as e:
            logger.error(f"Unexpected error with Fermilab API: {e}")
            yield "[ERROR] Unexpected error from Fermilab API."
    
    def health_check(self) -> bool:
        """Check whether the Fermilab API produces answer content."""
        stream = None

        try:
            stream = self.chat_completion(
                question="Hello",
                context="This is a test",
                timeout=10,
            )

            for chunk in stream:
                if not chunk or not str(chunk).strip():
                    continue

                if str(chunk).startswith("STATUS:"):
                    continue

                if str(chunk).startswith("[ERROR]"):
                    return False

                if str(chunk).startswith("SOURCES:"):
                    continue

                return True

            return False

        except Exception as e:
            logger.error(f"Fermilab API health check failed: {e}")
            return False

        finally:
            if stream is not None:
                stream.close()
