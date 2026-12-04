"""Generate Whisper-aligned Vietnamese .srt files for both Bản 1 (Memorial 20m FHD) and Bản 2 (Tribute 20m FHD)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(r"F:\AME_caine_003")


def fmt_srt(ms: int) -> str:
    ms = max(0, int(round(ms)))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    ff = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ff:03d}"


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    blocks = []
    for idx, (s, e, txt) in enumerate(cues, 1):
        blocks.append(f"{idx}\n{fmt_srt(int(round(s * 1000)))} --> {fmt_srt(int(round(e * 1000)))}\n{txt}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")


# Per-key Vietnamese cues relative to each WAV's 0.00s start (from verified Whisper timestamps)
EXPANSION_VI_CUES: dict[str, list[tuple[float, float, str]]] = {
    "mem_exp_01": [
        (0.00, 7.22, "Nhiều năm trước khi Alfred bước chân vào quảng trường nắng ấm ở Ý,\nGotham đã đẩy cả cậu chủ lẫn người quản gia đến bờ vực sụp đổ."),
        (8.26, 14.22, "Khi Joker gieo rắc hỗn mang, Alfred nhắc Bruce rằng\ncó những kẻ đơn giản chỉ muốn nhìn cả thế giới bốc cháy."),
        (15.04, 24.92, "Và khi James Gordon ngước lên dưới làn mưa sau cái chết của Harvey Dent,\nmọi hy sinh thầm lặng của Alfred đều khắc sâu trên tấm phù hiệu vỡ đôi ấy."),
    ],
    "mem_exp_02": [
        (0.00, 10.34, "Ngoài bức tường phòng thí nghiệm, nỗi đau ấy bắt đầu khi Cooper quỳ bên giá sách của con gái,\nhứa một ngày trở về mà chính thuyết tương đối sẽ kéo dài qua hàng thập kỷ."),
        (11.14, 21.64, "Từng cú ghép nối giữa mây băng, từng tiếng gào tuyệt vọng sau bụi tesseract\nđều quay về một câu hỏi ám ảnh Giáo sư Brand suốt đời:"),
        (22.54, 26.28, "Cha mẹ nợ con cái điều gì khi ngày mai không còn thời gian nữa?"),
    ],
    "mem_exp_03": [
        (0.00, 7.80, "Trong những hành lang xoay chuyển của Nolan, ngay cả trọng lực cũng mất đi sự chắc chắn,\nhành lang khách sạn lật nghiêng khi lính canh giao chiến giữa không trung."),
        (8.60, 18.86, "Thế nhưng hễ Inception chậm lại để thở, Nolan luôn đặt Sir Michael Caine ngay cạnh Cobb,\ngỡ bỏ mọi mánh khóe kiến trúc giấc mơ để chỉ còn một lời khẩn cầu:"),
        (18.86, 24.10, "Hãy bước ra khỏi mê cung, và trở về nhà với lũ trẻ đang ngóng đợi."),
    ],
    "mem_exp_04": [
        (0.00, 6.00, "Khi The Prestige cuối cùng vén bức màn nhung trong xưởng tối năm xưa,\nnỗi kinh hoàng không nằm ở cỗ máy — mà nằm ở lòng người."),
        (6.00, 17.26, "Alfred Borden và Robert Angier đốt sạch gia tài, hủy hoại đời nhau\nchỉ vì ba hồi bí mật của một màn ảo thuật."),
        (17.26, 24.60, "Và đứng giữa những bể kính ngập nước, Cutter là nhân chứng duy nhất\ntự hỏi vì sao hai gã thiên tài lại nhầm lẫn hủy diệt với điều kỳ diệu."),
    ],
    "mem_exp_05": [
        (0.00, 8.68, "Trước khi Tenet khép vòng lặp thời gian dưới đường hầm Stalsk Twelve,\nNeil mỉm cười nhìn người bạn sắp sửa sống những năm tháng hai người vừa đi qua."),
        (9.42, 15.16, "Đó chính là sự nghịch đảo ngọt ngào thấm đẫm suốt chặng đường\ncủa Christopher Nolan và Sir Michael Caine:"),
        (16.02, 24.98, "điều tưởng như lời chia tay trên màn ảnh lại vọng ngược qua tám tác phẩm bất hủ,\nnhắc ta rằng lòng trung thành đích thực chẳng bao giờ phai theo năm tháng."),
    ],
    "ess_01": [
        (0.00, 5.12, "Suốt hai thập kỷ điện ảnh của Christopher Nolan,\nnhững người hùng hiếm khi chiến đấu vì vương miện hay hào quang."),
        (6.10, 14.26, "Họ chiến đấu giữa thành phố đổ nát, ký ức vỡ vụn và những vì sao sắp tắt\ntrước kẻ thù thầm lặng hơn nhiều: sự đánh mất niềm tin vào nhau."),
        (14.82, 22.76, "Và mỗi khi khung hình trở nên quá choáng ngợp,\nmột giọng nói giữ vững điểm tựa, buộc ta nhìn thẳng vào cái giá của sự kiên định."),
    ],
    "ess_01b": [
        (0.00, 10.70, "Gotham không tan rã chỉ bởi một gã điên trong bộ vest tím.\nNó rạn vỡ khi niềm tin bình thường khuất phục trước nỗi sợ hãi."),
        (11.24, 18.68, "Vì thế Nolan đặt căn phòng thẩm vấn tăm tối cạnh câu hỏi nhức nhối từ dinh thự Wayne:\nkhi văn minh nhe nanh, ai còn giữ được lương tri?"),
    ],
    "ess_02": [
        (0.00, 11.24, "Hãy lắng nghe năm bộ phim đối đáp xuyên thể loại.\nKhi Joker khẳng định con người văn minh sẽ ăn thịt lẫn nhau, Alfred đáp lại bằng chân lý cũ kỹ nhất:"),
        (12.30, 14.34, "Chúng ta ngã xuống để học cách tự đứng dậy."),
        (15.04, 22.88, "Nhiều năm sau trong Tenet, Neil tiếp nối niềm tin ấy.\nTin vào quy luật vận hành của thế giới chưa bao giờ là cái cớ để khoanh tay."),
    ],
    "ess_03": [
        (0.00, 11.12, "Mọi cuộc chiến rồi cũng gửi hóa đơn về tận ngôi nhà có người đang đợi sau cánh cửa khóa.\nTrong chương hai, chiến trường không còn là góc phố — mà là chính thời gian."),
        (12.22, 19.54, "Một khi bạn làm cha, hay người gác đền suốt đời,\nbước chân ra cửa đồng nghĩa đánh cược vị trí của mình trong tương lai người thương."),
    ],
    "ess_03b": [
        (0.00, 7.58, "Khi Cooper lái xe rời nông trại giữa bụi mù cuộn xoáy,\nchiếc đồng hồ trên tay cha hóa thành nhịp đếm ngược nối liền hai thế giới."),
        (8.32, 18.96, "Mỗi giây trôi qua bên hố đen đốt cháy hàng thập kỷ trong phòng ngủ Murph,\nchứng minh hy sinh trong vũ trụ Nolan luôn phải đong đếm bằng chiếc đồng hồ tàn nhẫn."),
    ],
    "ess_04": [
        (0.00, 11.48, "Nhìn sự đối xứng nghiệt ngã giữa phi hành gia rời nông trại và quản gia rời dinh thự Wayne.\nCooper mỉm cười che giấu ngày về, còn Giáo sư Brand dựng cả trạm không gian trên một lời dối ngọt."),
        (11.60, 20.90, "Từ London đến Gotham, tình yêu trở nên nặng nề nhất\nkhi cách duy nhất để bảo vệ một người là chấp nhận để họ căm hận mình."),
    ],
    "ess_05": [
        (0.00, 12.02, "Ngay cả trong không gian năm chiều của tesseract, gào thét xuyên qua trọng lực sau giá sách,\nmột người cha vẫn van xin quá khứ giữ mình ở lại."),
        (12.90, 19.58, "Thế nhưng nơi giường bệnh cách Trái Đất hàng năm ánh sáng,\nmọi oán giận tan chảy thành bốn tiếng khẽ khàng: “Hãy tha thứ cho ta.” — “Không có gì phải tha thứ cả.”"),
    ],
    "ess_05b": [
        (0.00, 11.22, "Nghe lại nhịp cầu nối ấy sẽ thấy sức mạnh xuyên thấu mọi thế giới:\ndù ngước nhìn qua kệ sách giữa tinh vân hay quay lưng khỏi sảnh đá Gotham,"),
        (12.26, 16.12, "Nolan nhắc ta rằng tình yêu luôn đặt ra những câu hỏi mà quyền lực bất lực trả lời."),
    ],
    "ess_06": [
        (0.00, 12.10, "Khi thực tại trở nên quá sức chịu đựng, tâm trí con người xây những chiếc lồng ngụy trang thành phép màu.\nTừ ánh đèn khí London cổ kính đến đại lộ Paris gấp khúc, ảo ảnh là chốn trú ẩn ngọt ngào."),
        (12.82, 20.80, "Nhưng dù đứng cạnh bể nước ngầm hay lộn ngược vật lý trên hành lang khách sạn,\nmọi màn ảo thuật đều phải trả lời trước thế giới thật."),
    ],
    "ess_07": [
        (0.00, 11.36, "Đó là lý do Michael Caine luôn là chiếc la bàn của Nolan trong mọi mê cung.\nCutter gọi tên bí mật cốt lõi: làm biến mất thì dễ, mang nó trở về mới là điều khó nhất."),
        (12.08, 20.46, "Và trong Inception, Caine nói thẳng cách giải mã mê cung:\nhễ có Miles bước vào khung hình, giấc mơ khép lại và đời thật bắt đầu."),
    ],
    "ess_07b": [
        (0.00, 11.60, "Bên dưới sân khấu ngập nước ở London, The Prestige là tấm gương tối phản chiếu con quay của Cobb.\nMột kẻ chết mỗi đêm vì phép màu năm giây; kẻ kia trốn trong tầng mơ để tránh ký ức."),
        (11.60, 17.96, "Ở cả hai câu chuyện, chỉ khi buông bỏ ám ảnh, bức màn nhung mới khép lại bình yên."),
    ],
    "ess_08": [
        (0.00, 8.80, "Trước khi tiếng trống nổ tung và sự tĩnh lặng vỡ vụn,\nhãy nhớ điều thực sự làm nên lòng quả cảm: không phải sự chắc chắn sẽ thắng."),
        (9.66, 16.80, "Sự bất khuất bắt đầu đúng khoảnh khắc phép tính báo bất khả thi,\nnhưng vẫn có người quyết tâm xoay khớp theo quỹ đạo."),
    ],
    "ess_09": [
        (0.00, 12.60, "Hãy nghe một tiếng “Không” châm ngòi dây chuyền xuyên thế giới:\nlời thề của Alfred giữa tro tàn, cú khóa tàu của Cooper, và vần thơ Dylan Thomas qua giọng Michael Caine."),
        (12.60, 19.90, "Sẽ chẳng ai nhớ quả bom chưa từng phát nổ,\nnhưng những người gác đền thầm lặng vẫn đứng canh bất kể ngày đêm."),
    ],
    "ess_09b": [
        (0.00, 7.52, "Hãy nhìn cách từng người hùng chấp nhận sự vô danh như cái giá của bổn phận.\nBruce gánh tội thay để biểu tượng Harvey Dent được sống."),
        (8.48, 15.26, "Còn Neil bước ngược xuống cầu thang sập để thế giới mãi chẳng hay\nmột cuộc chiến vừa suýt bị đánh mất dưới chân mình."),
    ],
    "ess_10": [
        (0.00, 7.58, "Sau khi băng qua thiên hà, cứu lấy thành phố và bẻ cong dòng thời gian,\nChristopher Nolan không bao giờ khép phim bằng lễ diễu hành chiến thắng."),
        (8.38, 17.52, "Mọi giông bão tan vào ánh sáng ban ngày bình dị,\nđể lại hai người sống sót trao nhau một ánh nhìn giữa chốn đông người — tự do khỏi mọi mặt nạ."),
    ],
    "ess_11": [
        (0.00, 11.04, "Neil quay bước về định mệnh đảo chiều với nụ cười dành cho tình bạn chưa từng viết.\nAlfred tìm thấy bình yên bên quán cà phê sông Arno mà chẳng cần thốt một lời."),
        (11.64, 19.68, "Và tại cổng sân bay Los Angeles, Miles cuối cùng đón Dom Cobb về nhà,\nkhép trọn vòng tròn vẽ suốt năm kiếp người."),
    ],
    "ess_11b": [
        (0.00, 8.64, "Chẳng có bản kèn chiến thắng nào vang lên trong những cuộc hội ngộ cuối ấy.\nChỉ có nắng mai chạm muỗng cà phê ở Ý,"),
        (9.24, 16.24, "tiếng trẻ nhỏ cười vang dưới vườn nắng California,\nvà sự nhẹ nhõm lặng thầm của người thầy đã tròn phiên gác."),
    ],
    "ess_12": [
        (0.00, 6.22, "Tám lần đồng hành. Năm suy tưởng bất hủ về hy sinh, ảo ảnh và ân sủng."),
        (7.30, 14.26, "Sinh năm 1933 và sống mãi sau năm 2026,\nSir Michael Caine đã trao cho kiến trúc vĩ đại nhất của Christopher Nolan một trái tim đập bằng xương bằng thịt."),
        (14.26, 22.64, "Cảm ơn ông vì từng cảnh phim, từng bài học và từng lời tạm biệt lặng lẽ.\nHãy yên nghỉ nhé, Sir Michael."),
    ],
}

# Dialogue cues keyed by exact timeline `film` label + occurrence index per Act/Part
DIALOGUE_VI_BY_FILM_LABEL: dict[str, list[tuple[float, float, str]]] = {
    # New 4K dialogues for Memorial + Tribute
    "The Dark Knight (2008) — Interrogation": [
        (0.04, 4.00, "“Chúng chỉ tử tế chừng nào thế giới còn cho phép chúng tử tế.”"),
        (4.10, 11.20, "“Khi lâm vào đường cùng, đám người văn minh này... sẽ ăn thịt lẫn nhau.”"),
    ],
    "The Dark Knight (2008) — Gordon Finale": [
        (0.10, 3.20, "“Bởi vì đôi khi sự thật thôi là chưa đủ.”"),
        (3.40, 6.30, "“Đôi khi con người xứng đáng nhận được nhiều hơn thế.”"),
    ],
    "The Dark Knight (2008) — Silent Guardian": [
        (0.50, 4.50, "“Một người gác đền thầm lặng. Một người bảo vệ tỉnh thức.”"),
        (5.50, 8.80, "“Một kỵ sĩ bóng đêm.”"),
    ],
    "Interstellar (2014) — Ghost & Watch": [
        (0.02, 4.20, "“Một khi đã làm cha mẹ, ta trở thành bóng ma trong tương lai của con cái.”"),
        (4.50, 7.00, "“Bóng ma cần điều gì để tồn tại hả con?”"),
    ],
    "Interstellar (2014) — It's Necessary": [
        (0.20, 1.30, "“Không thể đâu.”"),
        (1.40, 3.80, "“Không. Đó là điều bắt buộc.”"),
    ],
    "Interstellar (2014) — Tesseract": [
        (0.02, 5.80, "“Giữ cha lại đi, Murph! Đừng để cha rời đi, Murph!”"),
        (6.00, 12.60, "“Đừng để tôi rời đi, Murph! Không! Không!”"),
    ],
    "The Prestige (2006) — Finale": [
        (0.02, 5.80, "“Cậu đi nửa vòng trái đất. Cậu đốt cả một gia tài.”"),
        (7.50, 13.70, "“Cậu đã làm những điều kinh khủng, Robert... để rồi chẳng vì điều gì sao?”"),
    ],
    "Tenet (2020) — Future in the Past": [
        (0.02, 4.20, "“Này, cậu chưa bao giờ kể cho tôi ai đã tuyển mộ cậu, Neil.”"),
        (5.00, 9.50, "“Chính cậu đấy. Cậu có một tương lai ở trong quá khứ.”"),
        (10.00, 17.50, "“Nhiều năm trước với tôi, nhiều năm nữa với cậu.”"),
        (17.80, 24.50, "“Với tôi, tôi nghĩ đây là đoạn kết của một tình bạn đẹp.”"),
    ],
    # Tribute Act 1-5 specific dialogue blocks
    "The Dark Knight — World Burn": [
        (0.10, 6.20, "“Có những kẻ chẳng tìm kiếm điều gì hợp lý như tiền bạc.”"),
        (6.50, 11.20, "“Chúng không thể bị đe dọa, thuyết phục hay thương lượng.”"),
        (11.40, 16.00, "“Có những kẻ chỉ muốn nhìn cả thế giới bốc cháy.”"),
    ],
    "The Dark Knight — Joker": [
        (0.04, 4.00, "“Chúng chỉ tử tế chừng nào thế giới còn cho phép.”"),
        (4.20, 11.20, "“Khi lâm vào đường cùng, những kẻ văn minh ấy... sẽ ăn thịt lẫn nhau.”"),
    ],
    "Batman Begins — I Failed": [
        (0.10, 4.20, "“Mọi thứ gia đình tôi, cha tôi gây dựng...”"),
        (4.50, 12.20, "“Tôi muốn cứu lấy Gotham. Nhưng tôi đã thất bại.”"),
    ],
    "Batman Begins — Why We Fall": [
        (0.10, 2.50, "“Vì sao chúng ta ngã xuống, thưa cậu chủ?”"),
        (3.80, 7.20, "“Để chúng ta học cách tự đứng dậy.”"),
    ],
    "TDK — Faith Rewarded": [
        (0.10, 3.00, "“Bởi đôi khi sự thật là chưa đủ.”"),
        (3.20, 6.30, "“Đôi khi người ta xứng đáng được thấy niềm tin của mình đền đáp.”"),
    ],
    "Tenet — Faith in Mechanics": [
        (0.10, 3.20, "“Điều gì đã xảy ra thì đã xảy ra rồi.”"),
        (3.40, 7.60, "“Đó là niềm tin vào quy luật thế giới — chứ không phải cái cớ để buông xuôi.”"),
    ],
    "Interstellar — Ghost of Future": [
        (0.02, 4.40, "“Một khi làm cha mẹ, ta là bóng ma trong tương lai của con mình.”"),
        (4.60, 7.30, "“Và bóng ma thì cần điều gì để tồn tại?”"),
    ],
    "Interstellar — It Says Stay": [
        (0.02, 5.20, "“Nó viết là Ở LẠI, bố ơi! Bố không tin con sao?”"),
        (5.50, 10.50, "“Nhìn đi bố! Nó viết là Ở LẠI!”"),
        (11.00, 14.80, "“Không đâu, bố nhất định sẽ trở về.”"),
    ],
    "Interstellar — Time Runs Slowly": [
        (0.02, 5.50, "“Thời gian của bố sẽ khác. Nó sẽ trôi chậm hơn rất nhiều.”"),
        (6.00, 11.50, "“Khi bố trở về, chúng ta sẽ so sánh với nhau.”"),
        (12.00, 17.20, "“Có khi lúc bố về, hai cha con mình còn bằng tuổi nhau nữa đấy.”"),
    ],
    "Interstellar — Plan A": [
        (0.02, 4.50, "“Chúng ta không sinh ra để cứu lấy thế giới này. Chúng ta phải rời bỏ nó.”"),
        (9.50, 18.00, "“Endurance — chuyến viễn chinh cuối cùng của nhân loại.”"),
    ],
    "TDKR — Never Bury You": [
        (0.02, 6.20, "“Ta đã khâu vết thương, nắn lại xương cho cậu. Nhưng ta sẽ không chôn cất cậu.”"),
        (6.50, 11.20, "“Ta đã chôn quá đủ người nhà Wayne rồi.”"),
        (11.60, 16.50, "“Rời đi là cách duy nhất để cậu hiểu: cậu không còn là người đàn ông đó nữa.”"),
        (16.80, 22.20, "“Cậu phải tìm lấy một con đường khác.”"),
    ],
    "Interstellar — Tesseract": [
        (0.02, 6.50, "“Giữ cha lại đi, Murph! Đừng để cha rời đi!”"),
        (7.50, 19.20, "“Đừng để tôi rời đi, Murph! Không! Không!”"),
    ],
    "Interstellar — Forgive Me": [
        (0.10, 4.80, "“Con biết hết rồi, Giáo sư ạ.” — “Chúng ta sẽ trở về.”"),
        (5.20, 7.80, "“Hãy tha thứ cho ta.”"),
        (8.00, 10.80, "“Không có gì cần phải tha thứ cả.”"),
    ],
    "The Prestige — Three Acts": [
        (0.10, 4.20, "“Mỗi màn ảo thuật vĩ đại đều gồm ba phần, hay ba hồi.”"),
        (4.80, 13.80, "“Phần đầu là Lời Hứa — ảo thuật gia cho bạn xem một vật bình thường.”"),
    ],
    "The Prestige — The Hardest Part": [
        (0.10, 6.50, "“Làm biến mất một thứ chưa đủ. Bạn phải mang nó quay trở về.”"),
        (7.00, 14.20, "“Đó là lý do cần hồi thứ ba — phần khó nhất, gọi là Đỉnh Cao.”"),
    ],
    "The Prestige — All For Nothing": [
        (0.04, 6.20, "“Cậu đi nửa vòng trái đất. Cậu vung cả một gia tài.”"),
        (6.80, 14.50, "“Cậu đã làm những chuyện thật sự kinh khủng, Robert.”"),
        (15.00, 28.50, "“Tất cả chỉ vì hư vô? Cậu chưa từng hiểu vì sao chúng ta làm thế sao?”"),
    ],
    "The Prestige — Make Them Wonder": [
        (0.02, 10.80, "“Thế giới vốn giản đơn, khốn khổ và đặc quánh từ đầu đến cuối.”"),
        (11.20, 21.80, "“Nhưng nếu lừa được họ dù chỉ một giây... bạn có thể khiến họ kinh ngạc.”"),
    ],
    "Film4 Q&A — Reality vs Dream": [
        (0.04, 6.50, "Tôi bảo Nolan: “Tôi chẳng hiểu đâu là giấc mơ, đâu là thực tại nữa.”"),
        (7.20, 14.00, "Cậu ấy đáp: “Cứ cảnh nào có ông xuất hiện, đó là thực tại.”"),
        (14.50, 22.00, "“Hễ có tôi trong cảnh thì là đời thật. Không có tôi thì là giấc mơ.”"),
    ],
    "Inception — Back to Reality": [
        (0.04, 5.80, "“Hãy quay về với thực tại đi, Dom. Xin con đấy, thực tại.”"),
        (6.40, 20.40, "“Lũ trẻ — cháu của ta — đang chờ cha chúng trở về nhà.”"),
    ],
    "Batman Begins — NEVER": [
        (0.04, 2.50, "“Ông vẫn chưa từ bỏ tôi sao?”"),
        (3.40, 4.70, "“Không bao giờ.”"),
    ],
    "Interstellar — Necessary": [
        (0.10, 1.40, "“Không thể đâu.”"),
        (1.50, 3.80, "“Không. Đó là điều bắt buộc.”"),
    ],
    "Interstellar — No Time for Caution": [
        (0.10, 3.80, "“Cooper, không còn lúc nào để thận trọng nữa đâu!”"),
    ],
    "Beat-Sync Climax — Rage Against Dying Light": [
        (0.10, 4.20, "“Đừng nhẹ nhàng bước vào màn đêm tĩnh lặng ấy.”"),
        (4.50, 11.50, "“Tuổi già phải rực cháy và gầm vang khi ngày tàn.”"),
        (11.80, 19.50, "“Hãy vùng lên, vùng lên chống lại ánh sáng đang lụi tàn.”"),
        (20.00, 30.80, "“Bởi lời hiền triết chẳng thể chẻ đôi tia chớp — hãy vùng lên chống lại ánh sáng đang lụi tàn!”"),
    ],
    "Tenet — Bomb That Didn't Go Off": [
        (0.04, 4.20, "“Vừa cứu cả thế giới. Không thể phó mặc cho may rủi.”"),
        (4.60, 8.60, "“Ta có thể thay đổi nếu làm khác đi không?”"),
    ],
    "Tenet — Only One That Did": [
        (0.02, 4.30, "“Chẳng ai quan tâm quả bom không phát nổ. Chỉ nhớ quả đã nổ thôi.”"),
    ],
    "TDK — A Dark Knight": [
        (0.04, 7.50, "“Bởi cậu ấy là người hùng Gotham xứng đáng, nhưng chưa phải lúc này.”"),
        (8.00, 18.00, "“Nên ta sẽ săn đuổi cậu. Vì cậu ấy chịu đựng được.”"),
        (22.00, 28.00, "“Một người gác đền thầm lặng. Một người bảo vệ tỉnh thức.”"),
        (28.50, 33.80, "“Một kỵ sĩ bóng đêm.”"),
    ],
    "Tenet — Beautiful Friendship": [
        (0.02, 4.80, "“Này, cậu chưa bao giờ kể ai tuyển mộ cậu, Neil.” — “Chính cậu đấy.”"),
        (5.50, 12.20, "“Cậu có một tương lai ở trong quá khứ.”"),
        (12.50, 17.00, "“Nhiều năm trước với tôi, nhiều năm nữa với cậu.”"),
        (17.50, 24.80, "“Với tôi, đây là đoạn kết của một tình bạn đẹp.”"),
    ],
    "TDKR — Florence Cafe Vision": [
        (0.10, 9.50, "“Bảy năm trời ta chờ đợi, mong rằng cậu đừng bao giờ quay trở lại.”"),
        (10.00, 22.00, "“Mỗi năm ta đều ghé Florence, ngồi ở quán cà phê ven sông Arno này...”"),
        (23.00, 33.50, "“Ta không mong cậu nhận ra ta. Chỉ cần nhìn thấy cậu, thấy vợ con cậu.”"),
        (34.00, 43.50, "“Cả hai chúng ta đều biết cậu đã vượt qua. Và cậu đã hạnh phúc.”"),
    ],
    "Inception — Welcome Home": [
        (0.04, 3.10, "“Chào mừng về nhà, anh Cobb.” — “Cảm ơn anh.”"),
    ],
    "Inception — Look Who's Here": [
        (0.10, 7.80, "“Nhìn xem ai về kìa.”"),
    ],
    "Film4 Q&A — A Dream For Me": [
        (0.02, 2.90, "“Và với tôi, tất cả như một giấc mơ đẹp. Xin cảm ơn.”"),
    ],
    "Tenet — Goodbye Sir Michael": [
        (0.04, 2.80, "“Tạm biệt, Sir Michael.”"),
    ],
}


def build_tribute_srt() -> None:
    acts_dir = BASE / "tribute_20m_fhd" / "acts"
    acts = ["act_01_shadow", "act_02_time", "act_03_illusion", "act_04_defiance", "act_05_daylight"]
    master_cues: list[tuple[float, float, str]] = []
    offset_s = 0.0

    for aid in acts:
        ad = acts_dir / aid
        tl = json.loads((ad / "timeline.json").read_text(encoding="utf-8"))
        nmap = json.loads((ad / "narr_map.json").read_text(encoding="utf-8"))
        clips = tl["clips"]
        act_cues: list[tuple[float, float, str]] = []

        i = 0
        while i < len(clips):
            c = clips[i]
            mode = c["audio_mode"]
            if mode in ("pause_ambient", "montage"):
                i += 1
                continue
            if mode == "narrator":
                wav_stem = Path(nmap[str(c["clip_id"])]).stem
                b_start = c["timeline_start_ms"] / 1000.0
                j = i + 1
                while j < len(clips) and clips[j]["audio_mode"] == "narrator" and Path(nmap[str(clips[j]["clip_id"])]).stem == wav_stem:
                    j += 1
                for rs, re, txt in EXPANSION_VI_CUES.get(wav_stem, []):
                    act_cues.append((b_start + rs, b_start + re, txt))
                i = j
            else:
                # Contiguous `source` block sharing same film label
                label = c["film"]
                b_start = c["timeline_start_ms"] / 1000.0
                j = i + 1
                while j < len(clips) and clips[j]["audio_mode"] == "source" and clips[j]["film"] == label:
                    j += 1
                b_end = clips[j - 1]["timeline_end_ms"] / 1000.0
                for rs, re, txt in DIALOGUE_VI_BY_FILM_LABEL.get(label, []):
                    s_t = min(b_end - 0.15, b_start + rs)
                    e_t = min(b_end, b_start + re)
                    if e_t > s_t + 0.1:
                        act_cues.append((s_t, e_t, txt))
                i = j

        write_srt(ad / "script_vi.srt", act_cues)
        for s, e, txt in act_cues:
            master_cues.append((offset_s + s, offset_s + e, txt))
        offset_s += tl["total_frames"] / 24.0
        print(f"Tribute {aid}: {len(act_cues)} cues (cum {offset_s:.2f}s)")

    out_srt = BASE / "tribute_20m_fhd" / "tribute_subtitles_vi.srt"
    write_srt(out_srt, master_cues)
    print(f"MERGED TRIBUTE SRT -> {out_srt} ({len(master_cues)} cues covering {offset_s:.2f}s)")


def build_memorial_srt() -> None:
    """Build exact Memorial 20m SRT shifting V1 block cues seamlessly past any inserted 4K/expansion blocks."""
    sys.path.insert(0, str(BASE))
    from _build_vi_subtitles import CUES_BY_PART as V1_CUES
    v1_sum = json.loads((BASE / "parts_timeline_summary.json").read_text(encoding="utf-8"))
    v1_parts_dir = BASE / "parts"

    new_parts_dir = BASE / "final_20m_fhd" / "parts"
    parts = ["part_00_hook", "part_01_batman", "part_02_interstellar", "part_03_inception", "part_04_prestige", "part_05_tenet", "part_06_ending"]
    master_cues: list[tuple[float, float, str]] = []
    offset_s = 0.0

    # New non-V1 WAV stems and Film labels inserted inside Bản 1
    new_wav_stems = set(EXPANSION_VI_CUES.keys())
    new_film_labels = {
        "The Dark Knight (2008) — Interrogation",
        "The Dark Knight (2008) — Gordon Finale",
        "The Dark Knight (2008) — Silent Guardian",
        "Interstellar (2014) — Ghost & Watch",
        "Interstellar (2014) — It's Necessary",
        "Interstellar (2014) — Tesseract",
        "The Prestige (2006) — Finale",
        "Tenet (2020) — Future in the Past",
    }

    def _extract_audio_blocks(tl_obj: dict, nmap_obj: dict | None = None) -> list[tuple[float, float, str, str]]:
        """Group contiguous clips into spoken/pause logical audio blocks: (start_s, end_s, mode, tag)."""
        cls = tl_obj["clips"]
        blocks: list[tuple[float, float, str, str]] = []
        idx = 0
        while idx < len(cls):
            c = cls[idx]
            mode = c["audio_mode"]
            st = c["timeline_start_ms"] / 1000.0
            cid = str(c["clip_id"])
            tag = Path(nmap_obj[cid]).stem if (nmap_obj and cid in nmap_obj) else c.get("film", "")
            k = idx + 1
            while k < len(cls):
                nx = cls[k]
                if nx["audio_mode"] != mode:
                    break
                if mode == "narrator" and nmap_obj:
                    ntag = Path(nmap_obj[str(nx["clip_id"])]).stem if str(nx["clip_id"]) in nmap_obj else nx.get("film", "")
                    if ntag != tag:
                        break
                elif mode == "source" and nx.get("film", "") != tag:
                    break
                k += 1
            en = cls[k - 1]["timeline_end_ms"] / 1000.0
            blocks.append((st, en, mode, tag))
            idx = k
        return blocks

    for pid in parts:
        tl_new = json.loads((new_parts_dir / pid / "timeline.json").read_text(encoding="utf-8"))
        nmap_new = json.loads((new_parts_dir / pid / "narr_map.json").read_text(encoding="utf-8"))
        p_old = v1_parts_dir / pid / "out" / "timeline.json"
        if p_old.is_dir():
            p_old = p_old / "timeline.json"
        tl_old = json.loads(p_old.read_text(encoding="utf-8"))

        new_blocks = _extract_audio_blocks(tl_new, nmap_new)
        old_blocks = _extract_audio_blocks(tl_old, None)

        # Pair old spoke/non-pause blocks sequentially against non-new spoken blocks in new_blocks
        old_spoken = [b for b in old_blocks if b[2] != "pause_ambient"]
        new_non_new_spoken = []
        part_new_cues: list[tuple[float, float, str]] = []

        for bs, be, mode, tag in new_blocks:
            if (mode == "narrator" and tag in new_wav_stems) or (mode == "source" and tag in new_film_labels):
                cues_src = EXPANSION_VI_CUES[tag] if mode == "narrator" else DIALOGUE_VI_BY_FILM_LABEL[tag]
                for rs, re, txt in cues_src:
                    part_new_cues.append((bs + rs, min(be, bs + re), txt))
            elif mode != "pause_ambient":
                new_non_new_spoken.append((bs, be, mode, tag))

        # Align each V1 cue to its containing old block and shift by exact (new_start - old_start)
        merged: list[tuple[float, float, str]] = []
        for s, e, txt in V1_CUES[pid]:
            mid = 0.5 * (s + e)
            best_i = min(range(len(old_spoken)), key=lambda idx: 0.0 if old_spoken[idx][0] - 0.5 <= mid <= old_spoken[idx][1] + 0.5 else min(abs(mid - old_spoken[idx][0]), abs(mid - old_spoken[idx][1])) + 1000.0)
            old_b = old_spoken[best_i]
            # Find same sequential slot (accounting for any split source blocks when counts match closely)
            new_b = new_non_new_spoken[min(best_i, len(new_non_new_spoken) - 1)]
            shift = new_b[0] - old_b[0]
            merged.append((s + shift, e + shift, txt))

        merged.extend(part_new_cues)
        merged.sort(key=lambda x: x[0])
        for k in range(len(merged) - 1):
            s0, e0, t0 = merged[k]
            s1 = merged[k + 1][0]
            if e0 > s1 - 0.04:
                merged[k] = (s0, max(s0 + 0.25, s1 - 0.04), t0)

        write_srt(new_parts_dir / pid / "script_vi.srt", merged)
        new_dur_s = tl_new["total_frames"] / 24.0
        for s, e, txt in merged:
            master_cues.append((offset_s + s, offset_s + e, txt))
        offset_s += new_dur_s
        print(f"Memorial {pid}: {len(merged)} cues (dur {new_dur_s:.2f}s, cum {offset_s:.2f}s)")

    out_srt = BASE / "final_20m_fhd" / "master_subtitles_vi.srt"
    write_srt(out_srt, master_cues)
    print(f"MERGED MEMORIAL SRT -> {out_srt} ({len(master_cues)} cues covering {offset_s:.2f}s)")


if __name__ == "__main__":
    build_memorial_srt()
    build_tribute_srt()
