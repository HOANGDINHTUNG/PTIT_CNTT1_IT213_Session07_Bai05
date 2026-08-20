# BÀI 5: SÁNG TẠO - Thiết kế hệ thống RAG CRM Ticket Assistant hoàn chỉnh

### 1. Sơ đồ luồng xử lý dữ liệu ASCII

```text
[CSKH / Client]
      │
      ▼ (1) POST /api/v1/tickets/rag-draft {complaint}
[ TicketController (Spring REST) ]
      │
      ▼ (2) Forward to TicketRagService
[ TicketRagService ]
      │
      ├─(3) Truy vấn VectorStore (Postgres/pgvector)
      │     SearchRequest.query(complaint).withTopK(3).withSimilarityThreshold(0.6)
      │
      ├─(4) Kiểm duyệt vòng ngoài (Defensive Validation)
      │     IF (results.isEmpty())
      │       │
      │       ▼ (4a) KHÔNG gọi LLM. Trả về Fallback ChatbotResponse (Email chuyển tiếp thủ công)
      │     ELSE
      │       │
      │       ▼ (4b) Trích xuất Content từ kết quả -> contextString
      │
      ├─(5) Nạp Prompt & Gọi ChatModel (LLM)
      │     Prompt = System(contextString) + User(complaint)
      │     LLM sinh ra Draft Email dựa trên Context
      │
      ▼ (6) Return ChatbotResponse (draftEmail, List<TicketDto>)
[ TicketController ]
      │
      ▼ (7) 200 OK (JSON)
[CSKH / Client]
```

### 2. Giải pháp thiết kế phòng thủ dữ liệu (Defensive Design)

Để bảo vệ hệ thống không bị mắc bẫy ảo giác (Hallucination) từ thẻ LLM và tối ưu nguồn tài nguyên:

- **Ngưỡng chặn Similarity**: Cấu hình cứng tham số `similarityThreshold(0.6)`. Nếu độ tương đồng dưới mức này, PGVector sẽ bị vứt bỏ lập tức ở mức CSDL.
- **Fail-Fast / Short-Circuit**: Kiểm tra `similarDocuments.isEmpty()`. Nếu mảng trả về rỗng, thay vì cố gắng nhồi vào LLM một Prompt rỗng khiến LLM "chế" ra câu trả lời ngẫu nhiên, Service ngay lập tức từ chối gọi LLM (giảm độ trễ truy vấn và chi phí API), và trả về một Fallback Message quy chuẩn có sẵn khuyên nhân viên chuyển mức (Escalate).
- **Truy vấn an toàn**: Dùng annotatation `@Transactional(readOnly = true)`. Mặc dù RAG đọc dữ liệu chứ không ghi, nhưng bản thân PGVector khi nhận lệnh Select similarity search sẽ mở connection. Đảm bảo transaction dạng `readOnly` khóa các bảng về trạng thái đọc, tối ưu cache ở mức ORM (Hibernate) và giúp DB nhả lock tài nguyên đi rất nhanh mà không tốn công cấp phát Snapshot.

### 3. Mã nguồn Java triển khai (DTOs, Service & Controller)

```java
// 1. DTO Classes
public record TicketDto(String id, String content, Double similarityScore) {}
public record ChatbotResponse(String draftEmail, List<TicketDto> references) {}
public record ComplaintRequest(String complaint) {}

// 2. Service Class
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.stream.Collectors;

@Service
public class TicketRagService {

    private final VectorStore vectorStore;
    private final ChatClient chatClient;

    public TicketRagService(VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
        this.vectorStore = vectorStore;
        this.chatClient = chatClientBuilder.build();
    }

    @Transactional(readOnly = true)
    public ChatbotResponse generateDraftResponse(String complaint) {
        // BƯỚC 1: Truy xuất vector tương đồng từ PostgreSQL
        SearchRequest searchRequest = SearchRequest.query(complaint)
                .withTopK(3)
                .withSimilarityThreshold(0.6);

        List<Document> similarDocuments = vectorStore.similaritySearch(searchRequest);

        // BƯỚC 2: Rào chắn phòng thủ chống Ảo giác (Fail-Fast)
        if (similarDocuments.isEmpty()) {
            String fallbackEmail = "Kính gửi quý khách, chúng tôi đã ghi nhận sự cố của ngài/bà. Đây là một trường hợp đặc biệt, hệ thống nội bộ đã tự động báo cáo lên Chuyên viên Hỗ trợ Cấp cao (Tier 2) để thẩm định và xử lý cho quý khách trong thời gian sớm nhất. Xin chân thành cáo lỗi vì sự bất tiện này!";
            // Trả về không cần gọi LLM (tiết kiệm API), references trống
            return new ChatbotResponse(fallbackEmail, List.of());
        }

        // BƯỚC 3: Xử lý dữ liệu tham chiếu (References)
        List<TicketDto> references = similarDocuments.stream()
                .map(doc -> {
                    // Extract distance / score if provided natively via metadata
                    Double score = (Double) doc.getMetadata().getOrDefault("distance", 0.0);
                    return new TicketDto(doc.getId(), doc.getContent(), score);
                })
                .collect(Collectors.toList());

        String contextTickets = similarDocuments.stream()
                .map(Document::getContent)
                .collect(Collectors.joining("\n\n---\n\n"));

        // BƯỚC 4: Ráp Prompt tĩnh và gọi LLM ChatModel
        String systemPrompt = """
            Bạn là một chuyên viên Chăm sóc Khách hàng chuyên nghiệp. Nhiệm vụ của bạn là soạn thư
            trả lời gợi ý cho [Khiếu nại] dựa TẬP TRUNG vào giải pháp nằm trong [Ngữ cảnh tài liệu].
            Tuyệt đối không hứa hẹn đền bù hay hoàn tiền nếu Ngữ cảnh không xuất hiện thông tin này.

            [Ngữ cảnh tài liệu (Ticket giải quyết cũ)]:
            %s
            """;
        String finalSystemPrompt = String.format(systemPrompt, contextTickets);

        String generatedDraft = chatClient.prompt()
                .system(finalSystemPrompt)
                .user(complaint)
                .call()
                .content();

        // BƯỚC 5: Tổng hợp và trả về
        return new ChatbotResponse(generatedDraft, references);
    }
}

// 3. REST Controller
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/v1/tickets")
public class TicketController {

    private final TicketRagService ticketRagService;

    public TicketController(TicketRagService ticketRagService) {
        this.ticketRagService = ticketRagService;
    }

    @PostMapping("/rag-draft")
    public ResponseEntity<ChatbotResponse> generateRagDraft(@RequestBody ComplaintRequest request) {
        if (request == null || request.complaint() == null || request.complaint().trim().isEmpty()) {
            return ResponseEntity.badRequest().build();
        }

        ChatbotResponse response = ticketRagService.generateDraftResponse(request.complaint());
        return ResponseEntity.ok(response);
    }
}
```

### 4. Giải trình chi tiết luồng xử lý và Tối ưu hóa transaction

1. **Luồng xử lý (Data Flow):** Request từ khách đi qua Controller dạng JSON `{"complaint":"..."}`. Service bắt lấy complaint mang đi tính Cosine Similarity ở VectorStore vớ limit = 3 và cutoff >= 0.6. Dữ liệu thô (nếu có) chia ngả: Các Document extract list `TicketDto` ném về Frontend (người dùng xem tham chiếu), content thì trộn làm biến nội suy cho System Prompt. ChatClient gửi lên LLM Cloud, đón body Markdown trả về bọc vào `ChatbotResponse` rồi Controller tuần tự họa JSON gửi 200 OK.
2. **Tối ưu Transaction `@Transactional(readOnly = true)`:** Thao tác Vector Search trên bản chất PostgreSQL (hỗ trợ bởi pgvector) vẫn phải thực thi trên các Data Node (thông qua Index HNSW/IVFFlat). Để Spring Boot không sinh ra Dirty Checking hoặc Snapshot Lock cho Hibernate EntityManager, `readOnly` vứt bớt overhead, đảm bảo query chạy nhanh nhất có thể.
3. **Phòng thủ đa tầng:** Ngăn Controller bằng `if-null`, chặn Service bằng `similarDocuments.isEmpty()`, và bọc Prompt bằng `Tuyệt đối không hứa hẹn đền bù` -> Hệ thống tuyệt hảo để ngăn chặn rủi ro thất thoát doanh thu của công ty.
